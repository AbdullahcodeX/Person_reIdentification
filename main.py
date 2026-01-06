# main.py
import sys
from scripts.register import register_person
from scripts.recognize import recognize

if __name__ == "__main__":
    mode = input("Choose mode: (r)egister or (rec)ognize: ").strip().lower()
    if mode == 'r':
        register_person()
    elif mode == 'rec':
        recognize()
    else:
        print("Unknown mode")
