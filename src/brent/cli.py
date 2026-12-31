"""Command line entry point."""

import argparse
import logging
import sys

from brent import data
from brent.config import Paths
from brent.risk import RiskModel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brent", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="run the whole analysis and rebuild the report")
    commands.add_parser("refresh", help="download the latest FRED data")
    ranges = commands.add_parser("range", help="show a likely price range from the saved model")
    ranges.add_argument("--days", type=int, default=1, help="trading days ahead (1 to 20)")
    ranges.add_argument("--coverage", type=float, default=0.9, help="0.5 to 0.99")
    ranges.add_argument("--price", type=float, help="starting price; default is the last one")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("pymc").setLevel(logging.WARNING)
    paths = Paths()
    try:
        if args.command == "run":
            from brent.pipeline import run

            run(paths)
            print(f"Report written to {paths.reports / 'findings.md'}")
        elif args.command == "refresh":
            data.refresh(paths.raw)
        else:
            model = RiskModel.load(paths.results / "risk_model.json")
            low, high = model.price_range(args.days, args.coverage, args.price)
            start = model.last_price if args.price is None else args.price
            print(
                f"From {start:.2f}, {args.coverage:.0%} range after {args.days} trading day(s): "
                f"{low:.2f} to {high:.2f} US dollars a barrel (model of {model.as_of})"
            )
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
