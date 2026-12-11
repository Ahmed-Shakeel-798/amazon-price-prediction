
"""
Load an entire product category in parallel.

The strategy:
1. Download the category's JSONL file.
2. Read the file in chunks of lines.
3. Submit each chunk to a separate worker process.
4. Each worker parses its chunk into Item objects.
5. Collect the results and return them.

Why processes instead of threads?

Parsing is CPU-intensive Python work (json.loads, regex, Pydantic).

Python's GIL (Global Interpreter Lock) generally allows only one
thread per interpreter to execute Python bytecode at a time.

Separate processes have separate Python interpreters and GILs,
so they can execute Python code in parallel on different CPU cores.
"""

import json
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Iterator

from tqdm.auto import tqdm

from pricer.items import Item
from pricer.parser import parse
from pricer.raw import download


# How many lines should we send to a worker in one task?
#
# Instead of sending one product at a time, we group 1000 JSON lines
# together. This reduces the overhead of communicating with workers.
CHUNK_SIZE = 1000


# Determine how many worker processes to create.
#
# os.cpu_count() returns the number of logical CPU cores.
#
# Example:
#   8 CPU cores -> 7 workers
#   4 CPU cores -> 3 workers
#
# We leave one core available for the main process, which handles
# reading files, submitting tasks and collecting results.
#
# The `or 2` handles cases where os.cpu_count() returns None.
# max(..., 1) ensures we always have at least one worker.
WORKERS = max((os.cpu_count() or 2) - 1, 1)


def parse_chunk(lines: list[str], category: str) -> list[Item]:
    """
    Worker function.

    Receives a chunk of raw JSON strings and converts each one
    into an Item object using the parser.

    IMPORTANT:
    This function runs inside a separate worker process when
    ProcessPoolExecutor is being used.
    """

    items = []

    # Process each JSON line independently.
    for line in lines:

        # json.loads converts a JSON string into a Python dictionary.
        #
        # parse() then applies our custom parsing/validation logic.
        #
        # It returns:
        #   Item object -> if the product passes parsing
        #   None        -> if the product should be discarded
        item = parse(json.loads(line), category)

        # Only keep successfully parsed products.
        if item is not None:
            items.append(item)

    # Return all valid Item objects from this chunk.
    return items


def chunks(path: Path, size: int = CHUNK_SIZE) -> Iterator[list[str]]:
    """
    Read a JSONL file lazily and yield chunks of lines.

    Why lazily?

    Imagine a JSONL file containing 5 GB of data.

    Reading the entire file using readlines() would load all
    5 GB into memory.

    Instead, this function reads one line at a time and yields
    a chunk whenever it reaches the specified size.

    Iterator[list[str]] means this function yields lists of strings
    rather than returning one large list.
    """

    with open(path, encoding="utf-8") as f:

        chunk = []

        # Iterate over the file one line at a time.
        for line in f:

            # Add the current line to the chunk.
            chunk.append(line)

            # Once the chunk reaches the required size,
            # yield it to whoever is consuming this generator.
            if len(chunk) == size:
                yield chunk

                # Start collecting the next chunk.
                chunk = []

        # The last chunk might contain fewer than `size` lines.
        #
        # For example, if the file has 2500 lines:
        #   Chunk 1: 1000 lines
        #   Chunk 2: 1000 lines
        #   Chunk 3:  500 lines
        #
        # This ensures those remaining 500 lines aren't lost.
        if chunk:
            yield chunk


class ItemLoader:

    def __init__(self, category: str):

        # Category being loaded, e.g. "Electronics".
        self.category = category

        # Number of raw product records read from the file.
        self.total = 0

        # Duration of the most recent load operation, in minutes.
        self.minutes = 0.0

    def load(self, workers: int = WORKERS) -> list[Item]:
        """
        Download and parse all products belonging to a category.

        Supports two execution modes:

        1. Sequential: one chunk is parsed at a time in the main process.
        2. Parallel: multiple chunks are parsed by separate processes.
        """

        # Record when loading begins so we can calculate execution time.
        start = datetime.now()

        print(f"Loading {self.category}", flush=True)

        # Download the raw JSONL file for this category.
        # The function returns the local filesystem path.
        path = download(self.category)

        # This list will contain all successfully parsed Item objects.
        #
        # self.total tracks the number of raw records read,
        # including records that might fail parsing.
        results, self.total = [], 0

        # ---------------------------------------------------------
        # MODE 1: SEQUENTIAL PROCESSING
        # ---------------------------------------------------------

        if workers <= 1:

            # chunks() produces one chunk at a time.
            for chunk in tqdm(chunks(path), desc=self.category, unit="chunk"):

                # Count the raw records in this chunk.
                self.total += len(chunk)

                # Parse the chunk in the current/main process.
                #
                # extend() adds every returned Item to results.
                # This is different from append(), which would
                # add the entire list as one nested element.
                results.extend(parse_chunk(chunk, self.category))

        # ---------------------------------------------------------
        # MODE 2: PARALLEL PROCESSING
        # ---------------------------------------------------------

        else:

            # deque is a double-ended queue.
            #
            # We use it to keep track of submitted tasks whose
            # results have not yet been collected.
            #
            # Each entry is a Future object returned by pool.submit().
            in_flight = deque()

            # Create a pool of worker processes.
            #
            # max_workers determines how many processes can
            # execute tasks concurrently.
            #
            # The `with` block automatically shuts down the pool
            # after all submitted work has completed.
            with ProcessPoolExecutor(max_workers=workers) as pool:

                # Read the input file chunk by chunk.
                for chunk in tqdm(chunks(path),
                                  desc=self.category,
                                  unit="chunk"):

                    # Count raw products read.
                    self.total += len(chunk)

                    # Submit this chunk to the process pool.
                    #
                    # submit() schedules parse_chunk() for execution.
                    #
                    # Arguments:
                    #   parse_chunk -> function the worker should execute
                    #   chunk       -> input data
                    #   category    -> category argument
                    #
                    # It immediately returns a Future object.
                    # A Future represents work that may still be running.
                    future = pool.submit(
                        parse_chunk,
                        chunk,
                        self.category
                    )

                    # Keep track of this submitted task.
                    in_flight.append(future)

                    # -------------------------------------------------
                    # MEMORY MANAGEMENT: BOUNDED TASK QUEUE
                    # -------------------------------------------------
                    #
                    # Why not submit every chunk immediately?
                    #
                    # A very large file could produce thousands of
                    # tasks. Keeping all their input data and results
                    # in memory could consume enormous amounts of RAM.
                    #
                    # We therefore limit outstanding tasks to:
                    #
                    #     workers * 4
                    #
                    # Example:
                    #   4 workers -> maximum 16 outstanding tasks.
                    #
                    # When we reach that limit, collect the oldest
                    # task's result before submitting more work.
                    if len(in_flight) >= workers * 4:

                        # popleft() removes the oldest Future.
                        #
                        # .result() blocks until that particular
                        # worker finishes and returns its result.
                        #
                        # The returned value is a list of Item objects.
                        #
                        # extend() merges those objects into results.
                        results.extend(in_flight.popleft().result())

                # -----------------------------------------------------
                # COLLECT REMAINING TASKS
                # -----------------------------------------------------
                #
                # The file has now been completely read.
                # However, some submitted tasks may still be running.
                #
                # Keep collecting their results until the queue is empty.
                while in_flight:

                    # Wait for the oldest remaining task to finish,
                    # retrieve its results, and remove it from the queue.
                    results.extend(in_flight.popleft().result())

        # Calculate how long the entire loading operation took.
        self.minutes = (
            datetime.now() - start
        ).total_seconds() / 60

        # Display the final statistics.
        #
        # len(results) = products that passed parsing.
        # self.total   = total raw products read.
        print(
            f"Completed {self.category}: "
            f"{len(results):,} of {self.total:,} kept "
            f"in {self.minutes:.1f} mins",
            flush=True
        )

        return results


def save_items(items: list[Item], path: Path) -> None:
    """
    Save parsed Item objects into a JSONL file.

    This acts as a checkpoint.

    Instead of downloading and parsing raw products every time,
    we can save the parsed objects and load them later.
    """

    # Ensure the destination directory exists.
    #
    # parents=True:
    #   Create missing parent directories.
    #
    # exist_ok=True:
    #   Don't raise an error if the directory already exists.
    path.parent.mkdir(parents=True, exist_ok=True)

    # Open the output file in write mode.
    with open(path, "w", encoding="utf-8") as f:

        # Write one Item per line.
        for item in items:

            # model_dump_json() serializes a Pydantic model
            # into a JSON string.
            #
            # "\n" separates each JSON object, preserving JSONL format.
            f.write(item.model_dump_json() + "\n")


def load_items(path: Path) -> list[Item]:
    """
    Load previously saved Item objects from a JSONL checkpoint.

    This skips the original raw parsing process.
    We simply reconstruct the Pydantic objects from saved JSON.
    """

    with open(path, encoding="utf-8") as f:

        # Read each line and reconstruct an Item object.
        #
        # model_validate_json():
        #   1. Reads the JSON string.
        #   2. Validates its fields against the Item model.
        #   3. Creates an Item instance.
        #
        # The list comprehension collects all reconstructed objects.
        return [
            Item.model_validate_json(line)
            for line in f
        ]
