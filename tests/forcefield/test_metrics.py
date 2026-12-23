import torch

from orb_models.common.models.graph_regressor import bucketed_mean_error
from orb_models.forcefield.models.forcefield_utils import forces_within_threshold


def test_forces_within_threshold():
    pred = torch.randn(10, 3)
    nodes = torch.tensor([5, 5])
    assert forces_within_threshold(pred, pred, nodes) == 1.0
    pred = torch.randn(10, 3)
    pred[:6, :] = 2
    target = torch.ones(10, 3) * 2
    nodes = torch.tensor([6, 4])
    assert forces_within_threshold(pred, target, nodes) == 0.5


def test_bucketed_mean_error_skips_graphs_without_nodes_in_bucket():
    # Graph 0 only has small forces; graph 1 has one small and one large force.
    target = torch.tensor([[0.01, 0.0, 0.0], [0.02, 0.0, 0.0], [0.03, 0.0, 0.0], [2.0, 0.0, 0.0]])
    pred = target.clone()
    pred[1, 0] += 0.3
    pred[3, 0] += 3.0
    batch_n_node = torch.tensor([2, 2])

    metrics = bucketed_mean_error(
        target, pred, bucket_by="target", thresholds=[0.1, 1.0], batch_n_node=batch_n_node
    )

    # Every graph has nodes in the lowest bucket: mean of the per-graph means.
    torch.testing.assert_close(metrics["bucket_-inf-0.10"], torch.tensor(0.025))
    # No node falls in the middle bucket, so there is no error to report.
    assert metrics["bucket_0.10-1.00"].isnan()
    # Only graph 1 has a node in the highest bucket; graph 0 must not count as a zero error.
    torch.testing.assert_close(metrics["bucket_1.00-inf"], torch.tensor(1.0))
