# Operating Systems Project — Pthreads, Processes, and Pipelines

## Overview

A **C** program that combines **pthreads**, **processes**, **pipes**, **mutexes**, and **semaphores** to run a staged computation inspired by **neural-network-style passes** over tabular numeric input: parallel **neuron** work, synchronization, and file-based reporting. Demonstrates **OS-level concurrency** beyond a single-threaded toy example.

## Technologies

C11 · POSIX threads (`pthread`) · POSIX semaphores · processes (`fork`), pipes, file I/O

## Features

- Reads comma-separated numeric rows from **`input.txt`**  
- Multi-phase execution with worker threads and inter-process communication (per source design)  
- Writes a detailed trace to **`output.txt`**  
- Demonstrates mutex-protected shared state and coordinated pipeline stages  

## How to run

**Intended for Linux or WSL** (POSIX APIs).

```bash
gcc -o nn_os i227435_i227441_B.c -pthread -lm
./nn_os
```

Ensure **`input.txt`** is present in the working directory (see `demo_input.txt` or your assignment format). Review **`output.txt`** after the run.

Native Windows without POSIX is not a target for this source as written—use **WSL** or adapt to your instructor’s Windows port if provided.

## Learning outcomes

- Coordinated **threads and processes** safely with locks and IPC  
- Debugged **nondeterministic** behavior (races, ordering, resource cleanup)  
- Connected **algorithmic structure** (layered computation) to **OS primitives**  
