import argparse
import json
import torch
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm
from pathlib import Path
import os
from data_loader import SecondCCDataset 
from model import VLM 
from utils.metrics import Metrics
from transformers import get_cosine_schedule_with_warmup

def train(args):
    # 1. Setup depends on device type
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    
    print(f"Device: {device} | Vision: {args.vision_type} | LLM: {args.llm_model} | Caption: {args.caption_method}")

    # 2. Initialize model
    model = VLM(
        fusion_type=args.fusion_type, 
        llm_model=args.llm_model, 
        vision_type=args.vision_type,
        prompt=args.prompt
    )
    model.to(device)

    warmup_lr = args.lr * 10
    optimizer = optim.AdamW(model.projector.parameters(), lr=warmup_lr)
    scaler = GradScaler()
    evaluator = Metrics(device)

    # 3. Data preparation
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent
    
    train_dataset = SecondCCDataset(
        json_path= project_root / "data" / "SECOND-CC-AUG.json", 
        data_root=project_root / "data", 
        llm_model=args.llm_model,
        split="train",
        caption_method=args.caption_method,
        merge_captions_path=args.merge_captions_path,
        llm_prompt=args.prompt
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
    )

    val_dataset = SecondCCDataset(
        json_path=project_root / "data" / "SECOND-CC-AUG.json",
        data_root=project_root / "data",
        llm_model=args.llm_model,
        split="val", 
        caption_method=args.caption_method,
        merge_captions_path=args.merge_captions_path,
        llm_prompt=args.prompt,
        tags_cache_name="unified_yolo_prompts.json"
    )
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    print("--- Starting Warm-up Phase (1 Epoch, High LR) ---")
    model.projector.train()
    for batch in tqdm(train_loader, desc="Warm-up"):
        optimizer.zero_grad()
        with autocast(device_type=device.type):
            output = model(batch['pixel_values_a'].to(device), batch['pixel_values_b'].to(device), 
                           batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['labels'].to(device))
            loss = output.loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    print("--- Transitioning to Fine-tuning Phase (Cosine Schedule) ---")
    #optimizer = optim.AdamW(model.projector.parameters(), lr=args.lr) # Reset LR

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(trainable_params, lr=args.lr)

    # 4. Initialize dynamic learning rate
    total_steps = len(train_loader) * (args.epochs - 1)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )

    # 5. Prepare evaluator
    experiment_results = {
        "config": vars(args), # save command line args
        "history": [] # store metrics for every epoch
    }
    best_bleu = -1.0

    # 6. Training loop
    for epoch in range(args.epochs):
        # ----- Training Phase ------
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")
         
        for batch in pbar:
            # Move all tensors to the detected device
            pixel_values_a = batch['pixel_values_a'].to(device)
            pixel_values_b = batch['pixel_values_b'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            # Forward Pass
            outputs = model(
                pixel_values_a=pixel_values_a,
                pixel_values_b=pixel_values_b,
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())  
        # ---- Evaluation phase -----
        all_preds = []
        all_targets = []
        print("\nCalculating metrics (Caption, CHAIR, AMBER & POPE)...")

        with torch.no_grad():
            for val_batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]"):
                # Extract images (batch_size=1 for val_loader)
                pix_a = val_batch['pixel_values_a'].to(device)
                pix_b = val_batch['pixel_values_b'].to(device)
                
                # --- A. Generate standard description ---
                if args.marine:
                    pred_caption = model.generate_marine(
                        pixel_values_a=pix_a,
                        pixel_values_b=pix_b,
                        input_ids_base=val_batch['input_ids_base'].to(device),
                        input_ids_guided=val_batch['input_ids_guided'].to(device),
                        tokenizer=val_dataset.tokenizer,
                        guidance_strength=args.guidance_strength,
                        device=device
                    )
                else:
                    pred_caption = model.generate(
                        pixel_values_a=pix_a,
                        pixel_values_b=pix_b,
                        tokenizer=val_dataset.tokenizer,
                        device=device
                    )
                all_preds.append(pred_caption)
                all_targets.append([val_batch['raw_caption'][0]])

                # --- B. Generative Evaluation (CHAIR & AMBER) ---
                gt_batch = val_batch['gt_changes']

                if isinstance(gt_batch, (tuple, list)):
                    gt_batch = gt_batch[0] if isinstance(gt_batch[0], dict) else gt_batch
                else:
                    gt_batch = [gt_batch]
                evaluator.compute_chair([pred_caption], gt_batch)
                evaluator.compute_amber([pred_caption], gt_batch)

                # --- C. POPE Discriminative Evaluation (VQA Mode) ---
                batch_probes = evaluator.pope.prepare_probes(gt_batch)
                vlm_answers = []
                
                # For each image in the batch (here 1 since bs=1)
                for i, image_probes in enumerate(batch_probes):
                    image_answers = []
                    for probe in image_probes:
                        
                        ans = model.generate(
                            pixel_values_a=pix_a[i:i+1],
                            pixel_values_b=pix_b[i:i+1],
                            tokenizer=val_dataset.tokenizer,
                            device=device,
                            prompt=probe["question"],  # On-the-fly prompt
                            max_new_tokens=5           # Just enough for "Yes" or "No"
                        )
                        image_answers.append(ans)
                    vlm_answers.append(image_answers)
                
                evaluator.compute_pope(vlm_answers, batch_probes)

        # --- End of validation epoch: Collect scores ---
        caption_scores = evaluator.compute_caption_quality(all_preds, all_targets)
        chair_scores   = evaluator.compute_chair_epoch()
        amber_scores   = evaluator.compute_amber_epoch()
        pope_scores    = evaluator.compute_pope_epoch()
        
        # Reset all accumulators for the next epoch
        evaluator.reset()
        
        avg_loss = epoch_loss / len(train_loader)

        # Merge all metrics into the record
        epoch_record = {
            "epoch": epoch + 1,
            "loss": avg_loss,
            "bleu4": caption_scores.get('bleu4', 0.0),
            "rougeL": caption_scores.get('rougeL_fmeasure', 0.0),
            "cider": caption_scores.get('cider', 0.0),
            "meteor": caption_scores.get('meteor', 0.0),
            "chair_i": chair_scores.get('chair_i', 0.0),
            "chair_s": chair_scores.get('chair_s', 0.0),
            "amber_f1": amber_scores.get('amber_f1', 0.0),
            "pope_f1": pope_scores.get('pope_f1', 0.0),
            "pope_yes_ratio": pope_scores.get('pope_yes_ratio', 0.0)
        }
        experiment_results["history"].append(epoch_record)
        
        # --- Clean console output ---
        print(f"\n[{'='*40}]")
        print(f" Epoch {epoch+1} Results")
        print(f"[{'='*40}]")
        print(f" Avg Loss : {avg_loss:.4f}")
        print("\n [Caption Quality]")
        print(f" BLEU-4   : {epoch_record['bleu4']:.4f}")
        print(f" ROUGE-L  : {epoch_record['rougeL']:.4f}")
        print(f" CIDEr    : {epoch_record['cider']:.4f}")
        print(f" METEOR   : {epoch_record['meteor']:.4f}")
        print("\n [Hallucination & Generative]")
        print(f" CHAIRi   : {epoch_record['chair_i']:.4f} (↓ better)")
        print(f" CHAIRs   : {epoch_record['chair_s']:.4f} (↓ better)")
        print(f" AMBER-F1 : {epoch_record['amber_f1']:.4f} (↑ better)")
        print(f" POPE-F1  : {epoch_record['pope_f1']:.4f} (↑ better)")
        print(f" POPE Yes%: {epoch_record['pope_yes_ratio']:.3f} (Warning if > 0.65)")
        print(f"[{'='*40}]\n")
        
        # 7. Save weights, metrics and captions
        checkpoint_dir = project_root / "data" / "checkpoints" / f"{args.caption_method}_{args.vision_type}_{args.fusion_type}_{args.llm_model}"
        epoch_dir = checkpoint_dir / f"epoch_{epoch+1}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        
        # Save Projector
        torch.save(model.projector.state_dict(), epoch_dir / "projector.pt")
        
        # Save LoRA Adapters
        model.language_model.save_pretrained(epoch_dir)

        if epoch_record['bleu4'] > best_bleu:
            best_bleu = epoch_record['bleu4']
            best_dir = checkpoint_dir / "best_model"
            best_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.projector.state_dict(), best_dir / "projector.pt")
            model.language_model.save_pretrained(best_dir)
        
        # Metrics file
        with open(checkpoint_dir / "metrics.json", "w") as f:
            json.dump(experiment_results, f, indent=4)

        # Generated captions for this epoch
        epoch_predictions = []
        for i in range(len(all_preds)):
            epoch_predictions.append({
                "sample_index": i,
                "ground_truth": all_targets[i][0],
                "generated_caption": all_preds[i]
            })
            
        preds_save_path = checkpoint_dir / f"predictions_epoch_{epoch+1}.json"
        with open(preds_save_path, "w") as f:
            json.dump(epoch_predictions, f, indent=4)