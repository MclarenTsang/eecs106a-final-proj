# Voice commands through Reachy's microphones and speaker

Say "Reachy, what do you see?" and Reachy answers through its own speaker: "I see two cups, an
apple and a bottle." Say "Reachy, go to the bottle" and the TurtleBot drives there, the same as
typing `bottle` on the field map and pressing **Drive to it**. Reachy says when it has found the
bottle and when the robot has arrived. "Stop" stops it at any time.

**Status (2026-12-15):** tested on a laptop with no robot. That covers the parser, the speech
detector, the audio link against a stand-in for the SDK, the field map client against a fake page,
and the whole chain from a synthesized voice through Whisper (7 of 7 sentences understood, about
0.8 s each on the Windows laptop's CPU). **Not tried on Reachy yet:** its microphones, its
speaker, and a real drive.

## How it fits together

```
Reachy's mics -> bridge.py (audio_link.py) == TCP 8107 ==> tools/voice_command.py on the laptop
                                                              speech detector -> Whisper -> parser
Reachy's speaker <- bridge.py <== TCP 8107 == OS text-to-speech <- reply
                                                              |
                                field map page (HTTP 8770): /state.json, /drive
                                                              |
                          field_map_node -> /eye/goal_object -> object_goal_node -> /goal -> planner
```

- **On Reachy**, `bridge.py` serves the microphones and speaker on port 8107 beside the camera
  (8106), from the SDK session it already has. It does no speech recognition: Reachy's CPU is busy
  with the camera, and Whisper is several times faster on the laptop.
- **On the laptop**, `tools/voice_command.py` runs outside ROS and outside Docker. It hears through
  Reachy, transcribes with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (`base.en`,
  offline after the first download), and speaks with the computer's own voice (`say` on macOS,
  System.Speech on Windows, espeak-ng on Linux), sent to Reachy's speaker.
- **It acts through the field map page**, the same `/state.json` and `/drive` the page's own
  buttons use. So no new ROS topic, and the page shows what the voice asked for.

## Run it

1. **Reachy:** copy the bridge over again (it has a new file, `audio_link.py`) and start it as
   usual (see [reachy_bridge/README.md](../reachy_bridge/README.md)). It prints
   `audio: waiting for the voice client on port 8107`. `--audio-port 0` turns the audio off.
2. **The stack**, with the page and driving on:

   ```bash
   ros2 launch eye_bringup robot.launch.py ... field_map:=true field_map_drive:=true field_map_host:=0.0.0.0
   ```

   In Docker, publish the page's port (`-p 127.0.0.1:8770:8770`, see
   [handoff.md](handoff.md#field-map-a-live-page-of-what-the-robots-know)).
3. **The laptop**, outside Docker, once:

   ```bash
   pip install -r tools/reachy_voice/requirements.txt
   ```

   then

   ```bash
   python tools/voice_command.py --reachy-host reachy-mini
   ```

   Reachy says "Hello. I am listening." What it hears and answers is printed too.

To try it without talking, `python tools/voice_command.py --text` reads typed sentences and still
answers through Reachy. With `--no-reachy` as well, it needs only the field map page.

## What it understands

Commands that move the robot need the wake word first, "Reachy" or "Eve", so talk in the room
doesn't send it anywhere. "Stop" never needs it.

| Say | What happens |
|---|---|
| Reachy, what do you see? / list the objects | "I see two cups, an apple and a bottle." (what is on the map now) |
| Reachy, go to / drive to / find the bottle | Sends the goal. Says "Found the bottle. On my way." and the field map's "Success! ..." on arrival |
| Reachy, where is the cup? | "The cup is 1.2 metres from the robot." |
| Reachy, status / are we there yet? | What `object_goal_node` is doing |
| Stop / cancel / halt | Stops the robot (sends an empty drive) |
| Reachy, help | Lists these |

Names are matched to the 80 classes YOLO knows: "mug" means cup, "water bottle" bottle, "phone"
cell phone, plurals and small mishearings are fine. Something YOLO can't detect ("spaceship") is
refused instead of sent. Something it knows but doesn't see right now is sent, and Reachy says it
will keep looking; after 20 s it says it still can't see it.

## Options

| Option | Default | What it does |
|---|---|---|
| `--reachy-host` | `$REACHY_HOST` or `reachy-mini` | where `bridge.py` runs |
| `--dashboard` | `http://127.0.0.1:8770` | the field map page |
| `--model` | `base.en` | `tiny.en` is faster, `small.en` hears better, or a local model folder |
| `--no-wake-word` | off | act on every sentence |
| `--text`, `--no-reachy` | off | type instead of talk; without Reachy at all |

## Things to check on the first run with Reachy

- The bridge prints the audio line. If it says "this SDK session has no audio device", the SDK
  opened no audio on this robot; check that `bridge.py` runs on Reachy itself, not on a laptop.
- Reachy hears you: the voice tool prints `heard: ...` after each sentence. If nothing is heard,
  the room may be louder than expected or the mics quieter. The detector's thresholds are in
  `tools/reachy_voice/listener.py` (`floor`, `ratio`).
- Reachy doesn't answer itself: while it speaks (and 0.4 s after) the microphones are ignored.
- The camera still runs at its usual rate with the voice tool connected.
- The robot really drives. Someone should be next to it with "stop" ready, and the field map's
  **Stop** button too.

## Files

| File | What it is |
|---|---|
| `reachy_bridge/audio_link.py` | Robot side: mics to 16 kHz mono 16-bit chunks, say messages to the speaker |
| `reachy_bridge/reachy_bridge/protocol.py` | Adds `AUDIO_PORT` and the audio, say, played and hush messages |
| `tools/voice_command.py` | The program you run |
| `tools/reachy_voice/listener.py` | Cuts the mic stream into sentences by loudness |
| `tools/reachy_voice/commands.py` | Sentence to command, spoken name to YOLO label, replies |
| `tools/reachy_voice/assistant.py` | What to do and say for each command, and the updates while driving |
| `tools/reachy_voice/speech.py` | Whisper, the OS voice, and the laptop end of the audio link |
| `tools/reachy_voice/dashboard.py` | The field map page as an API |
