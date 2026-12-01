"""Robot-dependent dimensions shared by the buffer, mdp and networks (derived from the active profile)."""

from .active_robot import NUM_J

STATE_DIM = 13 + 2 * NUM_J
XI_DIM = 4 + NUM_J
