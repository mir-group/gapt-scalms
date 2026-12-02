"""
Simulation protocol: frame index -> time and temperature.

All runs dump one frame per ps (2 fs timestep, every 500 steps). Heating and
quenching run at 20 K/ns between 300 and 773 K, with a 20 ns hold at 773 K.
"""

PS_PER_FRAME = 1.0
NS_PER_FRAME = PS_PER_FRAME / 1000.0

T_LOW = 300.0
T_HIGH = 773.0
RAMP_RATE_K_PER_NS = 20.0

SEGMENT_FRAMES = {
    "rampup": 23650,     # (773 - 300) K / 20 K/ns = 23.65 ns
    "ss": 20000,         # 20 ns hold at 773 K
    "rampdown": 23650,
}


def segment_offset_ns(segment):
    """Start time of *segment* within the full rampup -> ss -> rampdown run."""
    offset = 0.0
    for s in ("rampup", "ss", "rampdown"):
        if s == segment:
            return offset
        offset += SEGMENT_FRAMES[s] * NS_PER_FRAME
    raise ValueError(f"Unknown segment '{segment}'")


def frame_to_time_ns(frame, segment):
    """Time since the start of heating for a frame index within *segment*."""
    return segment_offset_ns(segment) + frame * NS_PER_FRAME


def rampup_time_ns(temperature, t_start=T_LOW):
    """Time into the heating ramp at which *temperature* is reached."""
    return (temperature - t_start) / RAMP_RATE_K_PER_NS


def heating_frame(temperature, t_start=T_LOW):
    """Frame index of the heating run at which *temperature* is reached."""
    # (T - T0) / rate [ns] * 1000 [ps/ns], one frame per ps. Written as a
    # product: dividing by NS_PER_FRAME = 0.001 can land just below an
    # integer and int() would truncate it.
    return int((temperature - t_start) / RAMP_RATE_K_PER_NS * 1000 / PS_PER_FRAME)
