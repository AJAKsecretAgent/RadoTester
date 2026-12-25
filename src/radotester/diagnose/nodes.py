"""Which nodes to measure: three ways of choosing a subset of the node set.

A choice is a tuple of node indices in the order of the plan's nodes.
"""

import numpy as np

from radotester.diagnose.dataset import DataSet
from radotester.diagnose.model import FittedModel, predict_probabilities
from radotester.diagnose.survey import FeatureLayout
from radotester.transforms import FloatArray


def farthest_point_order(directions: FloatArray) -> tuple[int, ...]:
    """Return every node, ordered so that each beginning is spread evenly.

    The first node is node 0. Each next one is the node whose beam direction
    is farthest from its nearest already chosen direction, the lowest index
    winning a tie. The first K entries are the K nodes spread evenly.

    Parameters
    ----------
    directions
        Unit vector of the beam of each node, shape (n, 3).
    """
    order = [0]
    nearest = np.linalg.norm(directions - directions[0], axis=1)
    for _ in range(len(directions) - 1):
        chosen = int(np.argmax(nearest))
        order.append(chosen)
        to_chosen = np.linalg.norm(directions - directions[chosen], axis=1)
        nearest = np.minimum(nearest, to_chosen)
    return tuple(order)


def node_importances(
    model: FittedModel,
    data: DataSet,
    layout: FeatureLayout,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the permutation importance of every node, shape (n_nodes,).

    The importance of a node is the accuracy of ``model`` on ``data`` less
    its accuracy once the four numbers of that node are shuffled among the
    samples, all four by the same shuffle. One shuffle is drawn from ``rng``
    and used for every node.
    """
    shuffle = rng.permutation(len(data))
    features_mm = data.features_mm

    def accuracy(rows_mm: FloatArray) -> float:
        predicted = np.argmax(predict_probabilities(model, rows_mm), axis=1)
        return float(np.mean(predicted == data.labels))

    intact = accuracy(features_mm)
    drops = []
    for node in range(layout.node_count):
        columns = layout.node_columns(np.array([node]))
        shuffled_mm = features_mm.copy()
        shuffled_mm[:, columns] = features_mm[shuffle][:, columns]
        drops.append(intact - accuracy(shuffled_mm))
    return np.array(drops)


def importance_order(importances: FloatArray) -> tuple[int, ...]:
    """Return the nodes from the most to the least important, ties by index."""
    return tuple(int(node) for node in np.argsort(-importances, kind="stable"))


def random_nodes(
    node_count: int, chosen_count: int, rng: np.random.Generator
) -> tuple[int, ...]:
    """Return ``chosen_count`` different nodes drawn from ``rng``, in index order."""
    chosen = rng.choice(node_count, size=chosen_count, replace=False)
    return tuple(int(node) for node in np.sort(chosen))
