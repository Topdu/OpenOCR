"""Route only the new tasks here, leaving OpenOCR's original CLI intact."""
import argparse
import sys

from .openocr import main as original_main


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument('--task')
    selected, _ = selector.parse_known_args(args)
    if selected.task in ('ocrv2', 'detv2', 'recv2', 'launch_openocrv2_demo'):
        from .v2.cli import unified_main
        return unified_main(args, demo=selected.task == 'launch_openocrv2_demo')
    if '-h' in args or '--help' in args:
        print('OpenOCRv2 tasks (run openocr --task ocrv2 --help for options):')
        print('  openocr --task ocrv2 --input_path image.jpg')
        print('  openocr --task detv2 --input_path image.jpg')
        print('  openocr --task recv2 --input_path word.jpg')
        print('  openocr --task launch_openocrv2_demo --server_port 7863\n')
    if argv is None:
        return original_main()
    previous = sys.argv
    try:
        sys.argv = [previous[0], *args]
        return original_main()
    finally:
        sys.argv = previous
