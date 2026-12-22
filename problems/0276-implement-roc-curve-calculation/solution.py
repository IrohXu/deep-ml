import numpy as np

def compute_roc_curve(y_true: list, y_scores: list) -> tuple:
    """
    Compute ROC curve points (FPR, TPR) for binary classification.
    
    Args:
        y_true: Binary ground truth labels (0 or 1)
        y_scores: Predicted scores/probabilities for the positive class
    
    Returns:
        Tuple of (fpr, tpr) where each is a list of floats
    """
    # Your code here
    y_scores = np.asarray(y_scores)
    y_true = np.asarray(y_true)

    # index = np.argsort(y_scores)
    # y_scores = y_scores[index]
    # y_true = y_true[index]
    threshold = np.unique(y_scores)[::-1]
    threshold = np.append(np.inf, threshold)
    n = threshold.shape[0]
    fpr = []
    tpr = []
    for i in range(0, n, 1):
        y_predict = (y_scores >= threshold[i])
        tp = (y_true==1) & (y_predict==1)
        tn = (y_true==0) & (y_predict==0)
        fp = (y_true==0) & (y_predict==1)
        fn = (y_true==1) & (y_predict==0)

        fpr.append(np.sum(fp) / (np.sum(fp) + np.sum(tn)))
        tpr.append(np.sum(tp) / (np.sum(tp) + np.sum(fn)))
    
    return (fpr, tpr)


