"""Compatibility imports for the consolidated depth package."""
from ffba.depth.lingbot import (
    DEFAULT_LINGBOT_MODEL,
    refine_projected_depths,
    run_lingbot_depth_refinement,
    run_lingbot_depth_refinement_from_dirs,
)

__all__ = ['DEFAULT_LINGBOT_MODEL', 'refine_projected_depths',
           'run_lingbot_depth_refinement', 'run_lingbot_depth_refinement_from_dirs']
