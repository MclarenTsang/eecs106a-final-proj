"""Voice commands for Reachy: hear a sentence, act on the field map, answer through Reachy.

tools/voice_command.py runs it. No ROS here: it talks to the field map's web page (the same
/state.json and /drive the page itself uses) and to Reachy's microphones and speaker through
the bridge's audio port.
"""
