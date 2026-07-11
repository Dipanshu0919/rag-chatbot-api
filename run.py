import os

import requests

while True:
    i = input("Enter msg: ")
    r = requests.post("http://localhost:8000/chat", json={"user_id":"u1","message":i,"data_path":"./knowledge/eauction.txt"})
    print(r.json()["answer"])
