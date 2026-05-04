# Spam Detection Project Fix: Show Trained Model on Web After Training

## Steps:
1. [ ] Update `src/components/model_trainer.py`: Modify `initiate_model_trainer` to return `report, best_model_name`.
2. [ ] Update `src/pipeline/train_pipeline.py`: Call trainer with unpacking `report, best_model_name = ...`; return both.
3. [ ] Update `src/pipeline/predict_pipeline.py`: Add `model_name` to return dict (e.g., "Latest Best Model").
4. [ ] Update `app.py`: In `/` predict, add `prediction["model_name"] = raw_pred.get("model_name", "")`.
5. [ ] Test: Kill server if running (`Ctrl+C`), `python app.py`, visit /train (shows model), / (predict shows model_name).
6. [ ] [DONE] attempt_completion
