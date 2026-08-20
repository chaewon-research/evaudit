"""Public generative validation entry point for EvAudit.

Runs the compact public example and the high-resolution executable path.
"""
from public_generative_example import main as compact_main
from public_highres_validation import main as highres_main

if __name__ == "__main__":
    compact_main()
    highres_main()
    print("public_generative_validation=PASS")
