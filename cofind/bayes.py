import numpy as np
from sklearn.linear_model import LogisticRegression


def platt_q(cm_val, cm_test, c_val, y_val):
    """q_y(x) = P(C=1 | x, Y=y): multi-label C logit, Platt-calibrated on validation images of class y."""
    out = {}
    for y in (0, 1):
        m = y_val == y
        f = LogisticRegression(C=1e6).fit(cm_val[m][:, None], c_val[m])
        out[y] = (f.predict_proba(cm_val[:, None])[:, 1], f.predict_proba(cm_test[:, None])[:, 1])
    return out


def shift(q1, q0, w):
    """Eq. 7: change in target log-odds under weights w[2y + c]."""
    return np.log((q1*w[3] + (1 - q1)*w[2])/(q0*w[1] + (1 - q0)*w[0]))
