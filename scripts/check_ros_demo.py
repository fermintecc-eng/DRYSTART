"""Run under the ROS system Python while demo.launch.py is active. No camera."""
import json,time
import rclpy
from rclpy.node import Node
from ads_interfaces.msg import AuthDecision
from std_msgs.msg import String

def main():
    rclpy.init();node=Node('ads_demo_verifier')
    decisions=[];audits=[]
    def decision(m):decisions.append((m.simulated,m.reason))
    def audit(m):
        try:audits.append(json.loads(m.data))
        except (json.JSONDecodeError,TypeError):pass
    node.create_subscription(AuthDecision,'/ads/auth_decision',decision,10)
    node.create_subscription(String,'/ads/receiver_log',audit,10)
    deadline=time.monotonic()+18
    try:
        while time.monotonic()<deadline:rclpy.spin_once(node,timeout_sec=.2)
    finally:
        node.destroy_node();rclpy.shutdown()
    accepted=[a for a in audits if a.get('accepted')]
    reasons={a.get('reason') for a in audits}
    checks={
        'messages_received':len(decisions)>10,
        'all_messages_are_simulated':bool(decisions) and all(x[0] for x in decisions),
        'authorized_event_received':len(accepted)>=1,
        'no_duplicate_consumption':len({(a.get('attempt_id')) for a in accepted})==len(accepted),
        'replay_blocked':'already_consumed' in reasons,
        'expired_blocked':'expired_or_future' in reasons,
        'denied_blocked':'not_authorized' in reasons,
    }
    print(json.dumps({'test':'ROS transport demo without camera','checks':checks,
                      'accepted_events':len(accepted)},ensure_ascii=False,indent=2))
    return 0 if all(checks.values()) else 1

if __name__=='__main__':raise SystemExit(main())
