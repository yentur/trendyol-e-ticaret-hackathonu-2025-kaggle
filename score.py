import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import warnings


warnings.filterwarnings('ignore')

class ParticipantVisibleError(Exception):
    pass

def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    '''
    This metric calculates the weighted mean group AUC for ordered and clicked items across all sessions.
    '''
    if row_id_column_name not in solution.columns or row_id_column_name not in submission.columns:
        raise ParticipantVisibleError(f"Row ID column '{row_id_column_name}' not found in both dataframes")
    
    if "prediction" not in submission.columns:
        raise ParticipantVisibleError("Submission must contain a 'prediction' column")
    
    if "ordered_items" not in solution.columns or "clicked_items" not in solution.columns:
        raise ParticipantVisibleError("Solution must contain 'ordered_items' and 'clicked_items' columns")
    
    if "all_items" not in solution.columns:
        raise ParticipantVisibleError("Solution must contain 'all_items' column")
    
    submission_dict = {}
    for _, row in submission.iterrows():
        session_id = row[row_id_column_name]
        
        predictions = [p.strip() for p in row["prediction"].split()]
        
        seen = set()
        unique_predictions = []
        for pred in predictions:
            if pred not in seen:
                seen.add(pred)
                unique_predictions.append(pred)
        
        submission_dict[session_id] = unique_predictions
    
    ordered_aucs = []
    clicked_aucs = []
    
    for _, row in solution.iterrows():
        session_id = row[row_id_column_name]
        
        if session_id not in submission_dict:
            continue
            
        predictions = submission_dict[session_id]
        
        all_items = []
        if isinstance(row["all_items"], str) and row["all_items"].strip():
            all_items = [item.strip() for item in row["all_items"].split()]
        
        predicted_set = set(predictions)
        gt_set = set(all_items)
        
        if predicted_set != gt_set:
            missing_in_predictions = gt_set - predicted_set
            extra_in_predictions = predicted_set - gt_set
            
            error_msg = f"Session {session_id}: predicted and ground truth item sets must be exactly the same."
            if missing_in_predictions:
                error_msg += f" Missing from predictions: {list(missing_in_predictions)}."
            if extra_in_predictions:
                error_msg += f" Extra in predictions: {list(extra_in_predictions)}."
            
            raise ParticipantVisibleError(error_msg)
        
        ordered_items = []
        if isinstance(row["ordered_items"], str) and row["ordered_items"].strip():
            ordered_items = [item.strip() for item in row["ordered_items"].split()]
        
        if ordered_items and len(predictions) > 0:
            y_true_ordered = []
            y_scores_ordered = []
            
            for i, pred in enumerate(predictions):
                y_true_ordered.append(1 if pred in ordered_items else 0)
                y_scores_ordered.append(len(predictions) - i)  
            
            if len(set(y_true_ordered)) > 1:
                try:
                    ordered_auc = roc_auc_score(y_true_ordered, y_scores_ordered)
                    ordered_aucs.append(ordered_auc)
                except ValueError:
                    pass
        
        clicked_items = []
        if isinstance(row["clicked_items"], str) and row["clicked_items"].strip():
            clicked_items = [item.strip() for item in row["clicked_items"].split()]
        
        if clicked_items and len(predictions) > 0:
            y_true_clicked = []
            y_scores_clicked = []
            
            for i, pred in enumerate(predictions):
                y_true_clicked.append(1 if pred in clicked_items else 0)
                y_scores_clicked.append(len(predictions) - i)  
            
            if len(set(y_true_clicked)) > 1:
                try:
                    clicked_auc = roc_auc_score(y_true_clicked, y_scores_clicked)
                    clicked_aucs.append(clicked_auc)
                except ValueError:
                    pass
    

    ordered_auc = np.mean(ordered_aucs) if ordered_aucs else 0.5  
    clicked_auc = np.mean(clicked_aucs) if clicked_aucs else 0.5   
    
    print("Ordered AUC: ", ordered_auc)
    print("Clicked AUC: ", clicked_auc)
    
    final_score = 0.7 * ordered_auc + 0.3 * clicked_auc
    
    return final_score