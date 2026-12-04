.. _community_models:

Community models
################

TORAX's modular architecture allows external physics models, ML surrogates,
and workflow couplings to be developed and maintained independently by the
fusion community. Below is a non-exhaustive list of open-source
third-party models that are currently coupled to TORAX. This list is
ever-evolving, so if you have a model that you would like to see included please
get in touch via the |torax_discussions|.

For instructions on building and registering custom models, see
:ref:`model-integration`.

.. note::
   These projects are developed and maintained externally by the community,
   not by the core TORAX team. Refer to each repository for installation
   instructions, licensing, citations, and support.

.. list-table::
   :header-rows: 1
   :widths: 15 15 36 16 18

   * - Model
     - Category
     - Description
     - Maintainer
     - Source code
   * - **TokaMaker**
     - Equilibrium
     - Time-dependent, free-boundary Grad-Shafranov equilibrium solver.
     - Open FUSION Toolkit team
     - |tokamaker_repo|
   * - **CHEASE-FS**
     - Equilibrium
     - Fast neural-network surrogate modeling pipeline for the CHEASE static
       equilibrium code.
     - Swiss Plasma Center (EPFL)
     - |chease_fs|
   * - **TGLFNN-ukaea**
     - Transport
     - Neural-network surrogate models for the TGLF quasilinear turbulent
       transport code.
     - UKAEA
     - |tglfnn_ukaea|
   * - **EPEDNN-mit**
     - Pedestal
     - Neural-network surrogate for EPED on a SPARC-like equilibrium.
     - MIT PSFC
     - |epednn_mit|
   * - **HPI2-NN**
     - Sources
     - Neural-network surrogate for the HPI2 pellet ablation and deposition
       code.
     - DIFFER
     - |hpi2nn|
   * - **TORAX-MUSCLE3**
     - Coupling
     - MUSCLE3 actor wrapper and IMAS coupling for distributed multiscale
       co-simulation workflows.
     - ITER Organization
     - |torax_muscle3|
