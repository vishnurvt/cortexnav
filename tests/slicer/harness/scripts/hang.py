"""Block the main thread for good; the runner's timeout must end it."""

import time

print("hanging now", flush=True)
while True:
    time.sleep(1)
