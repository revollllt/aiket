"""Calibrate per-SM cycle timestamps onto the GPU-wide nanosecond timeline."""
import argparse
import json
from pathlib import Path

from .calibration import (
    AnchorCalibrator, CalibratedSegment, ClockAnchor, DEFAULT_SM_CLOCK_MHZ, DEFAULT_SYNC_EVENT_NAME,
    HALF32, MASK32, MAX_NS_PER_CYCLE, MIN_NS_PER_CYCLE, calibrate_decoded_results, s32_delta, u32_delta,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('decoded_results', type=Path)
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--sm-clock-mhz', type=float, default=None)
    parser.add_argument('--sync-event', default=DEFAULT_SYNC_EVENT_NAME)
    options = parser.parse_args()
    raw = json.loads(options.decoded_results.read_text())
    calibrated, report = calibrate_decoded_results(
        raw, sync_event_name=options.sync_event, sm_clock_mhz=options.sm_clock_mhz
    )
    options.output.write_text(json.dumps(calibrated, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
