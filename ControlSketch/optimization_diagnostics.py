"""Read-only optimization probes; callers must preserve RNG around probes."""

import torch

from losses.geo_loss import grad_norm_ratio

EXTRA_GRAD_LOG_FIELDS = [
    "disp_all", "disp_surface", "disp_interior",
    "g_pos", "g_cov", "g_tan", "g_anc", "g_tpl",
    "g_pos_surface", "g_cov_surface", "g_tpl_interior",
    "edge_w_sum", "edge_nnz",
]


class DisplacementTracker:
    def __init__(self, points, canvas_width):
        self.scale = 512.0 / float(canvas_width)
        self.previous = [point.detach().clone() for point in points]

    @torch.no_grad()
    def record(self, points):
        points = list(points)
        if len(points) != len(self.previous):
            raise ValueError("Stroke count changed during displacement measurement")
        distances = [
            torch.linalg.vector_norm(point.detach() - previous, dim=-1).reshape(-1)
            for point, previous in zip(points, self.previous)
        ]
        value = (
            float(torch.cat(distances).mean().cpu()) * self.scale
            if distances else 0.0
        )
        self.previous = [point.detach().clone() for point in points]
        return {"disp_all": value, "disp_surface": value, "disp_interior": ""}


def term_gradient_norms(parameters, terms, criterion, logs):
    """Norms of scheduled, weighted terms on the actual optimization graph."""
    parameters = tuple(parameters)
    weights = {"pos": criterion.w_pos * logs["w_geo"],
               "cov": criterion.w_cov * logs["w_geo"],
               "tan": criterion.w_tan * logs["w_geo"],
               "anc": logs["w_anc"]}
    result = {}
    for name, weight in weights.items():
        weighted = weight * terms[name]
        result[f"g_{name}"] = grad_norm_ratio(
            parameters, weighted, weighted.detach().new_zeros(())
        )["g_sds"]
    result.update(g_tpl=0.0, g_pos_surface=result["g_pos"],
                  g_cov_surface=result["g_cov"], g_tpl_interior="")
    return result
