"""Verbatim-behaviour copies of MSA_Pairformer's scorers, for testing only.

Transcribed from yoakiyama/MSA_Pairformer `MSA_Pairformer/utils.py` so the package's
`metrics.py` can be checked against the reference it is supposed to match. Not
imported by the package itself.

Two deliberate differences from upstream are preserved here so the tests document
them rather than hide them:
  * `get_top_L_pairs` thresholds with `vals >= cutoff` and can therefore return MORE
    than L pairs when the L-th value ties. `metrics.precision_at_k` takes exactly k.
  * `get_p_at_l` uses `k = gt_contacts_a.shape[0]`, i.e. chain A's length when handed
    a non-square inter-chain block.
"""
import numpy as np


def get_p_at_k(gt_contacts_a, pred_contacts_a, minsep=24, upper_triangle=True):
    assert gt_contacts_a.shape == pred_contacts_a.shape
    if upper_triangle:
        triu_idx = np.triu_indices_from(gt_contacts_a, 1)
        mask = np.abs(triu_idx[0] - triu_idx[1]) >= minsep
        filtered_i, filtered_j = triu_idx[0][mask], triu_idx[1][mask]
    else:
        filtered_i, filtered_j = np.indices(gt_contacts_a.shape)
        filtered_i, filtered_j = filtered_i.flatten(), filtered_j.flatten()
    gt = gt_contacts_a[filtered_i, filtered_j]
    pred = pred_contacts_a[filtered_i, filtered_j]
    k = gt.sum()
    top_k_indices = np.argpartition(pred, -k)[-k:]
    return (gt[top_k_indices] == 1).sum() / k


def get_p_at_l(gt_contacts_a, pred_contacts_a, minsep=24, upper_triangle=True):
    assert gt_contacts_a.shape == pred_contacts_a.shape
    if upper_triangle:
        triu_idx = np.triu_indices_from(gt_contacts_a, 1)
        mask = np.abs(triu_idx[0] - triu_idx[1]) >= minsep
        filtered_i, filtered_j = triu_idx[0][mask], triu_idx[1][mask]
    else:
        filtered_i, filtered_j = np.indices(gt_contacts_a.shape)
        filtered_i, filtered_j = filtered_i.flatten(), filtered_j.flatten()
    gt = gt_contacts_a[filtered_i, filtered_j]
    pred = pred_contacts_a[filtered_i, filtered_j]
    k = gt_contacts_a.shape[0]
    top_k_indices = np.argpartition(pred, -k)[-k:]
    return (gt[top_k_indices] == 1).sum() / k


def jac_to_contact(jac, symm=True, center=True, diag="remove", apc=True):
    """TattaBio `categorical_jacobian_gLM2.ipynb`, transcribed."""
    X = jac.copy()
    Lx, Ax, Ly, Ay = X.shape
    if center:
        for i in range(4):
            if X.shape[i] > 1:
                X -= X.mean(i, keepdims=True)
    contacts = np.sqrt(np.square(X).sum((1, 3)))
    if symm and (Ax != 20 or Ay != 20):
        contacts = (contacts + contacts.T) / 2
    if diag == "remove":
        np.fill_diagonal(contacts, 0)
    if apc:
        ap = contacts.sum(0, keepdims=True) * contacts.sum(1, keepdims=True) / contacts.sum()
        contacts = contacts - ap
    if diag == "remove":
        np.fill_diagonal(contacts, 0)
    return contacts
