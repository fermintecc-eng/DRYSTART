# Proposed contract only. No landmark detector/classifier is bundled.
builtin_interfaces/Time stamp
string subject_id
bool landmarks_valid
bool calibrated
float32 ear
float32 mar
float32 yaw_deg
float32 pitch_deg
float32 roll_deg
# 0 unknown, 1 neutral, 2 eyes_closed, 3 outside_zone, 4 mouth_open
uint8 state
