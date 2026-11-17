"""Whose processes are on a GPU, by UID (not by user name).

draft_tables_sam3.other_users_on and ncond/train_n.other_users compare the user name from
`ps -o user=` with getpass.getuser(); when the name cannot be looked up (an NSS / LDAP hiccup),
ps prints the numeric UID and my own process counts as someone else's (11/17 07:04: "other
users on GPU-9badce25...: 1040"). Here the owner is `ps -o uid=` compared with os.getuid().
A process whose UID cannot be read (it ended, or ps failed) still counts as someone else's
("?"): when in doubt the worker leaves, as before.

    other_users_on(uuid) -> sorted labels of the other users' processes on the GPU
                            ("<user> (uid N)", or "?"); [] when none (or uuid not a GPU UUID)
"""

import os
import pwd
import subprocess


def _label(uid):
    try:
        return f"{pwd.getpwuid(uid).pw_name} (uid {uid})"
    except KeyError:
        return f"uid {uid}"


def other_users_on(uuid):
    if not uuid or not uuid.startswith("GPU-"):
        return []
    me = os.getuid()
    rows = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.splitlines()
    users = set()
    for row in rows:
        gpu, pid = [x.strip() for x in row.split(",")]
        if gpu != uuid:
            continue
        text = subprocess.run(["ps", "-o", "uid=", "-p", pid], capture_output=True, text=True).stdout.strip()
        if not text.isdigit():
            users.add("?")
        elif int(text) != me:
            users.add(_label(int(text)))
    return sorted(users)
