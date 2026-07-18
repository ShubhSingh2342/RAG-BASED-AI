import whisper
import json
import os

model = whisper.load_model("large-v2")
audios = os.listdir("audios")

for audio in audios:
    if "_" in audio: # to avoid sample.mp3
        number = audio.split("_")[0]
        title = audio.split("_")[1][:-4]
        print(number, title)
        # result = model.transcribe(audio= f"audios/sample.mp3",
        result = model.transcribe(audio= f"audios/{audio}",
                                  language="hi",
                                  task="translate",
                                  word_timestamps=False)
        
        chunks = []
        # segment represents a dictionary with multiple data present in a list
        for segment in result["segments"]:
            chunks.append({
                "number": number,
                "title": title,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"]
            })
        chunks_with_metadata = {"chunks": chunks, "text": result["text"]}
        # chunks has list of dictionaries

        with open(f"jsons/{audio}.json", "w") as f:
            json.dump(chunks_with_metadata, f)