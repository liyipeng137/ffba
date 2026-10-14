"""Optional GeoCalib optimizer adapter for shared centre-view experiments.

GeoCalib's fixed-focal ``simple_radial`` path indexes its distortion update
as if focal were still an active parameter. Correct that index locally;
network predictions, costs, derivatives, and optimization stay upstream.
"""


def create_shared_optimizer(camera_model="simple_radial", **optimizer_options):
    """Create an optional GeoCalib LM optimizer with one shared radial model.

    Supplying ``prior_focal`` in the optimizer's input fixes focal, following
    GeoCalib's existing convention. Gravity must remain free for each image.
    The supported experiment fits one shared focal (unless fixed) and k1.
    GeoCalib is imported only when this factory is called.
    """
    if camera_model != "simple_radial":
        raise ValueError("The GeoCalib adapter only supports simple_radial")
    if not optimizer_options.get("shared_intrinsics", True):
        raise ValueError("The GeoCalib adapter requires shared_intrinsics=True")

    from geocalib.lm_optimizer import LMOptimizer

    class SharedRadialOptimizer(LMOptimizer):
        def setup_optimization_and_priors(self, data=None, shared_intrinsics=False):
            super().setup_optimization_and_priors(data, shared_intrinsics)
            if self.camera_model.name() != "simple_radial":
                raise ValueError("The GeoCalib adapter only supports simple_radial")
            if not self.estimate_gravity:
                raise ValueError("The GeoCalib adapter requires free per-image gravity")
            if self.estimate_dist:
                start = 2 * int(self.estimate_gravity) + int(self.estimate_focal)
                self.dist_delta_dims = tuple(
                    range(start, start + self.camera_model.num_dist_params())
                )

    return SharedRadialOptimizer(
        {
            **optimizer_options,
            "camera_model": camera_model,
            "shared_intrinsics": True,
        }
    ).eval()
