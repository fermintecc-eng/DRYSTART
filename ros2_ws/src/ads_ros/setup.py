from setuptools import setup
from glob import glob
setup(name='ads_ros', version='0.15.0', packages=['ads_ros'],
      package_data={'ads_ros': ['hmi.html']},
      data_files=[('share/ament_index/resource_index/packages',['resource/ads_ros']),
                  ('share/ads_ros',['package.xml']),
                  ('share/ads_ros/launch',glob('launch/*.launch.py'))],
      install_requires=['setuptools'], zip_safe=True,
      maintainer='Automated Dry Start team', maintainer_email='team@example.invalid',
      description='Prototype observation adapter, no vehicle actuation', license='Proprietary',
      entry_points={'console_scripts':['http_bridge = ads_ros.bridge:main',
                                      'virtual_receiver = ads_ros.receiver:main',
                                      'demo_publisher = ads_ros.demo_publisher:main',
                                      'demo_manual = ads_ros.demo_manual:main',
                                      'hmi = ads_ros.hmi_node:main']})
