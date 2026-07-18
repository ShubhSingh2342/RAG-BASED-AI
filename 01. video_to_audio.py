# converts videos to mp3
import os
import subprocess

files = os.listdir("videos")
for file in files:
    tutorial_number = file.split(".mp")[0].split(" Tutorial ")[1]
    if " _ " in file:
        file_name = file.split(" _ ")[0]
    else:
        file_name = file.split("  Sigma")[0]
    print(tutorial_number, file_name)
    # conversion
    subprocess.run(["ffmpeg", "-i", f"videos/{file}", f"audios/{tutorial_number}_{file_name}.mp3"])