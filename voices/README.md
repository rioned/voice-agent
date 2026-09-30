# Extra relay voices

This folder is scanned on every voice request, alongside the synthesis
project's own `voices/` folder. Drop a clean `.wav` of one consenting speaker
here — ideally 5–15 seconds of speech, little background noise — named for its
label: `Keza.wav` appears as **Keza**. No restart needed.

A name here wins over the same name in the other project, so you can add or
override a voice without touching that project.

What selecting a voice does, and what it does not promise, is documented in the
synthesis project: `/home/kali/kinya_tts_env/webapp/voices/README.md`. In short:
the recording is encoded into a 512-dimension speaker vector passed into VITS.
It is not a gender preset, and it is not a guarantee of faithful cloning.
