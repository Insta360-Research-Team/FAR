"""Exploration termination test (mixin for PanoramicActiveReconNode).

Stop when the frontier count drops below a fraction of its peak
(N_t < eta * N_peak, i.e. no active boundary cluster remains), or when no
reachable viewpoint exists. Completion is only allowed once the frontier has
been established (_active_peak > 0), so an empty map at take-off does not
count as done.
"""
import rospy
import numpy as np


class TerminationMixin:
    """Termination check, mixed into PanoramicActiveReconNode."""

    def _update_termination(self, best_score=None):
        """Set exploration_done if the termination rule holds.

        :param best_score: diagnostic only; used to track peak_score.
        """
        # peak_score is for the overlay display only, not for termination.
        if best_score is not None and best_score > self.peak_score:
            self.peak_score = float(best_score)
        if self.exploration_done:
            return

        fv = getattr(self, '_frontier_voxel', None)
        if self._frontier_voxel_enable and fv is not None:
            # n_active_clusters() already applies the eta * peak gate.
            n_active = fv.n_active_clusters()
            no_vp = bool(getattr(self, '_frontier_only', False)
                         and getattr(self, '_fv_no_observable', False))
            # Take-off guard: before any frontier exists the count is trivially
            # zero, which would end exploration immediately.
            started = getattr(fv, '_active_peak', 0) > 0
            if started and (n_active == 0 or no_vp):
                self.exploration_done = True
                rospy.logwarn("=" * 70)
                rospy.logwarn("[PAR] EXPLORATION COMPLETE (frontier_voxel%s) N=%d wp",
                              " no-vp" if no_vp else "", len(self.visited_positions))
                rospy.logwarn("=" * 70)
            else:
                rospy.loginfo_throttle(5.0,
                    "[PAR] frontier_voxel active boundary=%d clusters → keep exploring", n_active)
        else:
            # Without the frontier layer this function never declares completion.
            rospy.loginfo_throttle(5.0, "[PAR-DBG] occ=%d (no frontier_voxel, no auto-completion)",
                                   self.grid.num_occupied)
