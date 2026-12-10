"""tools/field_map: the files that show the dashboard for an already-running ROS container.
No ROS and no docker: the forwarder is run against a local echo server, the rest is file checks."""
import asyncio
import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELD_MAP = ROOT / 'tools' / 'field_map'
LISTEN_ONLY = ROOT / 'tools' / 'zenoh' / 'listen_only.json5'


def load_forward():
    spec = importlib.util.spec_from_file_location('field_map_forward', FIELD_MAP / 'forward.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_forwarder_passes_bytes_both_ways():
    forward = load_forward()

    async def echo(reader, writer):
        writer.write(await reader.read(100))
        await writer.drain()
        writer.close()

    async def run():
        target = await asyncio.start_server(echo, '127.0.0.1', 0)
        target_port = target.sockets[0].getsockname()[1]
        proxy = await forward.serve('127.0.0.1', target_port, listen_host='127.0.0.1', listen_port=0)
        proxy_port = proxy.sockets[0].getsockname()[1]
        try:
            reader, writer = await asyncio.open_connection('127.0.0.1', proxy_port)
            writer.write(b'hello field map')
            await writer.drain()
            reply = await asyncio.wait_for(reader.read(100), 2)
            writer.close()
            return reply
        finally:
            proxy.close()
            target.close()

    assert asyncio.run(run()) == b'hello field map'


def test_udp_only_profile_has_one_loopback_udp_transport():
    root = ET.parse(FIELD_MAP / 'udp_only.xml').getroot()
    ns = {'p': 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'}
    descriptors = root.findall('.//p:transport_descriptor', ns)
    assert len(descriptors) == 1
    assert descriptors[0].findtext('p:type', namespaces=ns) == 'UDPv4'
    assert [a.text for a in descriptors[0].findall('.//p:address', ns)] == ['127.0.0.1']
    assert root.findtext('.//p:useBuiltinTransports', namespaces=ns) == 'false'
    assert not [e for e in root.iter() if 'SHM' in (e.text or '').upper()]   # text, not the comment


def test_scripts_only_listen_and_never_prune():
    dash = (FIELD_MAP / 'dash_only.sh').read_text()
    attach = (FIELD_MAP / 'attach.sh').read_text()
    assert 'drive:=false' in dash
    assert 'ROS_LOCALHOST_ONLY' not in dash
    assert 'ROS_LOCALHOST_ONLY=' not in attach
    assert 'prune' not in attach


def test_files_have_lf_line_endings():
    files = [p for p in FIELD_MAP.iterdir() if p.is_file()] + [LISTEN_ONLY]
    assert len(files) >= 5
    for path in files:
        assert b'\r' not in path.read_bytes(), path.name
