import subprocess
import sys

def run_script(script_name):

    print(f"==== Running {script_name} ====")
    result = subprocess.run([sys.executable, script_name], check=True)
    if result.returncode == 0:
        print(f"{script_name} finished successfully!\n")
    else:
        print(f"{script_name} failed!\n")

if __name__ == "__main__":
    # run_script("./code_MindSpore/Demo_Local.py")
    run_script("./code_MindSpore/Demo_TST.py")