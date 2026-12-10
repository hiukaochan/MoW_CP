"""Model-merging baselines on the open_clip task_vectors checkpoints (the ones MoW uses).

Each method is ported from its official code; see README "Baselines" for sources and settings.
`main_baseline.py` fits a method on D_fit and scores it on D_test; every builder returns a
`features(x, p)` callable that maps images (and the gate probabilities, used only by methods that
route on the gate) to image features h(x).
"""
