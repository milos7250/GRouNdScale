Installation
------------
There are multiple ways to install GRouNdScale, depending on your preferences and requirements. Choose the installation method that best suits your needs:

**1.** **Docker Setup**:
   If you want a quick and hassle-free installation with GPU support, you can use Docker. This method is recommended if you prefer a pre-configured environment.

   - **Option A:** `Using Pre-built Docker Image (Recommended) <#option-a-using-pre-built-docker-image-recommended>`_:
     We provide a pre-built Docker image for GRouNdScale that is already configured with CUDA support for GPU acceleration. This option is the most convenient and straightforward way to get started.

   - **Option B:** `Building Docker Image from Dockerfile <#option-b-building-docker-image-from-dockerfile>`_: 
     Building the Docker image from the Dockerfile allows you to further finetune our provided environment to your specific requirements. It also provides the advantage of knowing exactly which dependencies and configurations are being used in your experiments. This option is ideal if you want fine-grained control or if you need to make modifications to GRouNdScale's default setup. 

**2.** `Local Installation <#id1>`_: 
   If you prefer greater control over your environment, you can opt for a local installation of GRouNdScale. This option is particularly recommended if you plan to use GRouNdScale as a foundation for new projects.

**3.** `Apptainer <#apptainer-setup>`_:
   Most HPC clusters restrict the use of docker, as it can be used to gain root access to the host system. Apptainer is a secure and compatible alternative for containerization.

System Requirements
~~~~~~~~~~~~~~~~~~~

Training needs an NVIDIA GPU with CUDA; its demands on the CPU and host memory are modest. The values below were
measured for one training run (causal controller and causal GAN) of a typical model: 1000 TFs, 9000 target genes,
15 regulating TFs per target, batch size 1024 and 5 critic iterations, on 66,579 PBMC68k cells with 10,000 genes, on
an NVIDIA A100. They are minimum requirements for such a model: smaller models (fewer genes or TFs, fewer TFs per
target, smaller batches) can run with less GPU memory and RAM, while larger models need more, mainly GPU memory.

.. list-table::
   :header-rows: 1
   :widths: 10 20 20 50

   * - Resource
     - Minimum
     - Recommended
     - Notes
   * - GPU
     - 16 GB of memory (8 GB with the low-memory settings)
     - 24 GB of memory or more
     - The reference model used up to 13.4 GiB. The low-memory settings in
       `Runtime Environment Variables <tutorial.html#runtime-environment-variables>`_ remove about 6 GiB of this at
       no cost in speed; with them, its training steps fit in 8 GiB. GPU memory grows with the number of target genes:
       about 18 GiB with all 16,789 targets of PBMC68k.
   * - CPU
     - 2 cores
     - 4-8 cores
     - Training keeps about one core busy, and its steps were as fast with 2 CPU threads (one core with
       simultaneous multithreading) as with 16. More cores only shorten the compilation at the start of training:
       14 minutes in total with 16 threads, 16 with 8, 21 with 4 and 29 with 2, against about 90 hours for 500,000
       steps of the reference model.
   * - RAM
     - 16 GB
     - 32 GB
     - The reference model peaked at 11.5 GiB with 2 to 16 CPU threads. It trained within a 16 GB limit and was
       stopped for lack of memory at 9 GB. Memory grows only slowly with the dataset; every training run on all
       17,789 PBMC68k genes fit within 24 GB.
   * - Disk
     - 20 GB
     - 50 GB or more
     - Checkpoints take most of the space: 1.4 GB for each causal GAN checkpoint of the reference model (2.2 GB for
       the full-genome PBMC68k model) and 0.35 GB for each controller checkpoint. The example configuration saves 10
       and 2 of them; a larger ``save frequency`` saves fewer. The container image takes 3.4 GB (a local Conda
       environment about 7 GB).

Set ``OMP_NUM_THREADS`` to the number of cores minus two (at least 1) and ``TORCHINDUCTOR_COMPILE_THREADS`` to the
number of cores, as described in `Runtime Environment Variables <tutorial.html#runtime-environment-variables>`_.

.. include:: docker.rst
.. include:: local_installation.rst
.. include:: apptainer.rst
