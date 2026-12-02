# Recording plan: harder clips

Goal: find where the counter fails. About 60 or more real crossings in total, across 8 to 10 clips.
Record straight from the camera. Do not cut clips in an app that adds black bars.
Close the Head-Counter app while recording, so the camera is free.

## Each clip, in four steps

1. Record (one line, change the name each time):
   python -m door_counter.record --source "<camera address>" --seconds 60 --out clips/group3-01.mp4

2. Write the truth file by watching the raw clip in a player that shows seconds (VLC).
   One line per person per crossing: `12.5 in`  or  `13.0 out`  (up the picture = in, down = out).
   Two people crossing together are two lines. Do this before looking at any counter output.
   Save as clips/group3-01.truth.txt. Never send command output into this file.

3. Run the counter (one line), with a preview copy to look at:
   python -m door_counter.baseline --source clips/group3-01.mp4 --position 0.47 --inside above --confidence 0.30 --model yolo26s_openvino_model --truth-file clips/group3-01.truth.txt --preview clips/preview/group3-01.mp4

4. Paste the whole output here. The preview clip shows boxes, the line, a clock and each counted crossing,
   so any miss can be found by time.

## What to record (start with the first six)

| Name | What to do | Passes |
|---|---|---|
| group3 | Three people walk close together: in, turn around below the camera, back out | 3 in + 3 out |
| shoulder | Two people side by side, shoulders touching, in and out | 3 in + 3 out |
| opposite | One person goes in while another goes out, passing each other at the line | 4 |
| fast | Fast walking, then jogging, in and out | 3 each way each speed |
| stopback | Walk up to the line, stop 3 seconds, turn back WITHOUT crossing. Then one real crossing | 3 stop-backs + 1 real |
| line-dance | Step over the line and back, over and back, a few times (jitter test) | 3 |
| carry | Large box, backpack, trolley bag or umbrella, in and out | 2 each |
| single-file | Four people close behind one another, 0.5 second apart | 2 in + 2 out |
| crowd | As many people as you can get, mixed directions | 2 |
| look | Dark clothes on the dark carpet, a hat or shawl, a very tall and a short person | 2 |
| evening | Empty hall in evening light, then one walker, if the light changes in the day | 1 |

Fewer than 3 helpers is fine: reuse the same people, and change clothes between passes when you can.

## Keep clips private

The clips show real people. Add this line to .gitignore so they never go to GitHub:
clips/**/*.mp4
