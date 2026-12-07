"""Runs the command lines of a text file one after another (a detached job on the shared workstation).
usage: python seq_jobs.py JOBS.txt"""
import shlex
import subprocess
import sys

for line in open(sys.argv[1]):
    line = line.strip()
    if line:
        print(">>", line, flush=True)
        print("rc", subprocess.call([sys.executable, "-u", *shlex.split(line, posix=False)]), flush=True)
