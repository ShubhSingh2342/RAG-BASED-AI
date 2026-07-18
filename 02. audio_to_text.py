import whisper
import json
model = whisper.load_model("large-v2")
result = model.transcribe(audio="audios/sample.mp3",
                          language="hi",
                          task="translate")
# print(result["text"])
chunks = []
for segment in result["segments"]:
    # segment here is a dictionary
    chunks.append({
        "start": segment["start"],  # type: ignore
        "end": segment["end"],  # type: ignore
        "text": segment["text"] # type: ignore
        })

with open("output.json", "w") as f:
    json.dump(chunks, f)