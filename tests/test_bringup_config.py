"""The real-robot launch config: the Fast DDS profile is valid and robot.launch.py uses it."""
import os
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BRINGUP = os.path.join(ROOT, 'src', 'eye_bringup')
NS = {'f': 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'}
RAW_720P_BGR = 1280 * 720 * 3


def test_fastdds_profile_fits_raw_720p_images_in_shared_memory():
    root = ET.parse(os.path.join(BRINGUP, 'config', 'fastdds_shm.xml')).getroot()
    shm = [t for t in root.iterfind('.//f:transport_descriptor', NS) if t.findtext('f:type', namespaces=NS) == 'SHM']
    assert len(shm) == 1
    assert int(shm[0].findtext('f:segment_size', namespaces=NS)) >= 4 * RAW_720P_BGR   # room for a few frames
    participant = root.find('f:participant', NS)
    assert participant.get('is_default_profile') == 'true'
    used = [e.text for e in participant.iterfind('.//f:userTransports/f:transport_id', NS)]
    assert 'udp' in used and shm[0].findtext('f:transport_id', namespaces=NS) in used   # other machines still work
    assert participant.findtext('.//f:useBuiltinTransports', namespaces=NS) == 'false'


def test_robot_launch_sets_the_profile_and_setup_installs_it():
    launch = open(os.path.join(BRINGUP, 'launch', 'robot.launch.py')).read()
    assert "SetEnvironmentVariable('FASTRTPS_DEFAULT_PROFILES_FILE'" in launch
    assert "'fastdds_shm.xml'" in launch
    assert "glob('config/*.xml')" in open(os.path.join(BRINGUP, 'setup.py')).read()
