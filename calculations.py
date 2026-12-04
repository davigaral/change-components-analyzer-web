import numpy as np
import pandas as pd


def build_transition_matrix(from_values, to_values, class_values):
    """Build a square transition matrix: rows=from class, columns=to class."""
    from_values = np.asarray(from_values, dtype=np.int64)
    to_values = np.asarray(to_values, dtype=np.int64)
    classes = np.asarray(class_values, dtype=np.int64)

    if from_values.shape != to_values.shape:
        raise ValueError("Los dos mapas deben tener el mismo número de píxeles válidos.")

    n = len(classes)
    lookup = {int(value): i for i, value in enumerate(classes)}
    try:
        row = np.fromiter((lookup[int(v)] for v in from_values), dtype=np.int64)
        col = np.fromiter((lookup[int(v)] for v in to_values), dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Se ha encontrado una clase no incluida: {exc}") from exc

    encoded = row * n + col
    return np.bincount(encoded, minlength=n * n).reshape(n, n).astype(np.int64)


def calculate_extent_components(matrix, class_values):
    """
    Equations 2-5 in Pontius & Fonseca:
    quantity, allocation exchange, allocation shift.
    Gains are positive; losses are reported as negative values.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    classes = list(class_values)
    n = len(classes)
    rows = []

    for k in range(n):
        gain_total = matrix[:, k].sum()
        loss_total = matrix[k, :].sum()

        quantity_gain = max(0.0, gain_total - loss_total)
        quantity_loss = min(0.0, gain_total - loss_total)

        exchange = (
            np.minimum(matrix[k, :], matrix[:, k]).sum()
            - matrix[k, k]
        )
        allocation_shift = (
            (gain_total - matrix[k, k])
            - quantity_gain
            - exchange
        )

        rows.extend([
            {
                "Clase": classes[k],
                "Componente": "Quantity",
                "Ganancia": quantity_gain,
                "Pérdida": quantity_loss,
            },
            {
                "Clase": classes[k],
                "Componente": "Allocation Exchange",
                "Ganancia": exchange,
                "Pérdida": -exchange,
            },
            {
                "Clase": classes[k],
                "Componente": "Allocation Shift",
                "Ganancia": allocation_shift,
                "Pérdida": -allocation_shift,
            },
        ])

    return pd.DataFrame(rows)


def calculate_alternation_components(ordered_maps, class_values):
    """
    Equations 6-10 in Pontius & Fonseca.

    For each pixel r, M_ijr counts how many times the pixel transitions
    from class i to class j during the selected time series. The method
    computes per-pixel alternation quantity, exchange and shift, then
    sums exchange and shift over pixels.

    Repeated trajectories are grouped to reduce computation where many
    pixels share the same temporal sequence.
    """
    maps = [np.asarray(a, dtype=np.int64).ravel() for a in ordered_maps]
    if len(maps) < 3:
        raise ValueError(
            "Alternation Exchange y Alternation Shift requieren al menos "
            "tres fechas (dos intervalos)."
        )
    if any(a.shape != maps[0].shape for a in maps):
        raise ValueError("Todos los mapas deben tener el mismo número de píxeles.")

    trajectories = np.stack(maps, axis=1)
    unique_trajectories, frequencies = np.unique(
        trajectories, axis=0, return_counts=True
    )

    classes = list(class_values)
    class_to_index = {int(value): i for i, value in enumerate(classes)}
    n = len(classes)

    exchange_totals = np.zeros(n, dtype=np.float64)
    shift_totals = np.zeros(n, dtype=np.float64)

    for trajectory, frequency in zip(unique_trajectories, frequencies):
        transition_counts = np.zeros((n, n), dtype=np.float64)
        for t in range(len(trajectory) - 1):
            i = class_to_index[int(trajectory[t])]
            j = class_to_index[int(trajectory[t + 1])]
            transition_counts[i, j] += 1

        for k in range(n):
            gain_total = transition_counts[:, k].sum()
            loss_total = transition_counts[k, :].sum()

            quantity_gain_pixel = max(0.0, gain_total - loss_total)
            exchange_pixel = (
                np.minimum(transition_counts[k, :], transition_counts[:, k]).sum()
                - transition_counts[k, k]
            )
            shift_pixel = (
                gain_total
                - transition_counts[k, k]
                - quantity_gain_pixel
                - exchange_pixel
            )

            exchange_totals[k] += exchange_pixel * int(frequency)
            shift_totals[k] += shift_pixel * int(frequency)

    rows = []
    for k, class_value in enumerate(classes):
        rows.extend([
            {
                "Clase": class_value,
                "Componente": "Alternation Exchange",
                "Ganancia": exchange_totals[k],
                "Pérdida": -exchange_totals[k],
            },
            {
                "Clase": class_value,
                "Componente": "Alternation Shift",
                "Ganancia": shift_totals[k],
                "Pérdida": -shift_totals[k],
            },
        ])

    return pd.DataFrame(rows)


def components_to_dataframe(frames):
    return pd.concat(frames, ignore_index=True)


def matrix_to_dataframe(matrix, class_values):
    return pd.DataFrame(
        np.asarray(matrix),
        index=[str(x) for x in class_values],
        columns=[str(x) for x in class_values],
    )
