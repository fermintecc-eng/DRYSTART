# Prototype observation. Consumer must enforce freshness and one-time use.
builtin_interfaces/Time stamp
builtin_interfaces/Time valid_until
string source_instance
string attempt_id
string subject_id
bool algorithm_authorized
bool start_observation_valid
bool rgb_demo
bool camera_ready
string reason
# True only for synthetic ROS transport tests. Receiver rejects these by default.
bool simulated
