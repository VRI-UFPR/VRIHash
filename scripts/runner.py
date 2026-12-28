import subprocess
import sys

command_1 = [
    sys.executable,
    './ImageDistorter.py',
    '-m', 'rotation',
    '-i', 'MetaTestset_1'
]

command_2 = [
    sys.executable,
    './ImageDistorter.py',
    '-m', 'crop_rotation',
    '-i', 'MetaTestset_1'
]

command_3 = [
    sys.executable,
    './ImageDistorter.py',
    '-m', 'rotation',
    '-i', 'MetaTestset_2'
]

command_4 = [
    sys.executable,
    './ImageDistorter.py',
    '-m', 'crop_rotation',
    '-i', 'MetaTestset_2'
]


subprocess.run(command_1)
subprocess.run(command_2)
subprocess.run(command_3)
subprocess.run(command_4)
