===========
XRDPipeline
===========

..
        Not currently set up with pypi and others; leaving the template in for later.
        .. image:: https://img.shields.io/pypi/v/xrdpipeline.svg
                :target: https://pypi.python.org/pypi/xrdpipeline

        .. image:: https://img.shields.io/travis/AZjk/xrdpipeline.svg
                :target: https://travis-ci.com/AZjk/xrdpipeline

        .. image:: https://readthedocs.org/projects/xrdpipeline/badge/?version=latest
                :target: https://xrdpipeline.readthedocs.io/en/latest/?version=latest
                :alt: Documentation Status




A package for automated 2D XRD data masking and integration.

..
        * Free software: MIT license
        * Documentation: https://xrdpipeline.readthedocs.io.


Features
--------

* Automated analysis pipeline for incoming or existing 2D XRD data
* Outlier masking and classification into spot or texture sources
* UI to display results live

Installation
------------

This software was designed for Python version 3.10.8, download this version of python from https://www.python.org/downloads/release/python-3108/

Create a project folder on your local machine, set up a `virtual environment`_ in that folder by:

.. _`virtual environment`: https://docs.python.org/3/library/venv.html

Open your terminal or command prompt, navigate to your project folder, and run: 
Windows: ``python -m venv .venv``
macOS/Linux: ``python3 -m venv .venv``
Note, .venv is the name of the folder for the environment. you may pick a different name

Activate the virtual environment by:
Windows: ``.venv\Scripts\activate``
macOS/Linux: ``source .venv/bin/activate``

then run:

``git clone https://github.com/AdvancedPhotonSource/XRDdatapipeline.git``

..
        The cookiecutter template applied by Miaoqi should let this be pip-installable, but it needs to be registered with pypi first.
        In the meantime, the URL will need to be updated if/when this repository moves.

To install dependencies, navigate to where ``requirements.txt`` is, and run:

``python -m pip install -r requirements.txt``

These commands should install this module and all of its prerequisites.

..
        fmask and polymask should work fine for Windows, but need to be recompiled in Linux.
        Need to include extra steps, ie installing and running the compiler
        Add extra linux_requirements.txt to install it, add the makefile for compiling

If you just want to run the pipeline without using the UI, you can instead set up the virtual environment with:

``python -m pip install -r requirements_noui.txt``

Instructions: Pipeline
----------------------

To launch the analysis pipeline, ensure your virtual environment is running and run:

``python src/xrdpipeline/pipeline_queue.py``

This will open the pipeline UI. You may also create a .bat file to activate the enviroment and launch the pipeline. It should contain the following two lines:

```
call path\to\your\virtualenv\Scripts\activate
python path\to\your\XRDdatapipeline\src\xrdpipeline\pipeline_queue.py
```

The input directory is where the analysis pipeline will watch for incoming XRD images and add them to the queue to be processed.

The output directory will hold results such as outlier mask files, integrated powder patterns, and other statistical information.

The configuration file can be created using the pipeline's calibration program, or loaded from an existing .imctrl (GSAS-II) or .poni (PyFAI) file.
To create a new configuration file from scratch, click "open calibration program" button and follow the guidelines provided inside.
In the calibration program, set the detector pixel sizes before using ``Load imctrl`` to import existing calibration parameters and integration settings.
If using a .poni file, you must manually enter the integration range, number of integration bins, and polarization to correct for.
If using an .imctrl file, you may optionally overwrite the configuration values.

The flat-field file, experimental mask, and bad pixel masks are optional.
The ``Open Mask Creation Program`` button will launch ``mask_widget.py`` file for generating an experimental mask.
When an input directory is specified, both the calibration and mask creation programs start their image selection dialogs there.
The mask creation program also starts its image-control and immask file dialogs there.
It is recommended to block out sections such as the beamstop and sample environment shadow that should not contribute to the analysis.
The pipeline will automatically mask out dead (zero intensity) pixels, but if there is a known detector mask, place it in the bad pixel mask.

Before starting, choose whether you wish to process images already existing in the input directory by selecting the box in the lower left.

Advanced Settings let you customize certain threshold values or skip parts of the pipeline entirely.
There is a Restore Defaults button for the Advanced Settings should you wish to return to the defaults for a later run.

When you are ready to begin processing images, hit the Start button.
Pause will finish processing the current image but cause the program to wait before processing any further images;
it will still gather new images into the queue.
Clear queue will cause the program to continue watching the directory, but clear any current images from the queue.
Stop will clear the queue, complete the current process, and clear the cache of information used for each image.
If you wish to adjust any settings, you must stop the process and start it again.

Instructions: No-UI Pipeline
----------------------------

To launch the analysis pipeline without using the UI, ensure the virtual environment is running and run:

``python src/xrdpipeline/pipeline_queue.py -i /path/to/input/directory -o /path/to/output/directory -c /path/to/config/file -n``

This will run over all valid image files in the input directory.
There are further arguments you can use to customize the pipeline as thoroughly as using the UI; for a list of these arguments, check the help option with:

``python src/xrdpipeline/pipeline_queue.py -h``

If you want to run part of the pipeline, you can run either the cache creation or the a single iteration over a single input file with the commands:

``python src/xrdpipeline/pipeline/cache_creation.py -i /path/to/test/image.tif -o /path/to/output/directory -c /path/to/image/control/file.imctrl``

``python src/xrdpipeline/pipeline/pipeline_iteration.py -f /path/to/image.tif -i /path/to/input/directory -o /path/to/output/directory -c /path/to/cache/file.npy``

Both of these have further options as well, also accessible through the help option.

Instructions: Results UI
------------------------

A user interface displaying the results of the analysis pipeline may be run alongside that pipeline to get a live view of its output.
To run this, use the ``Open Data Viewer`` button in the main pipeline UI, or alternatively, type in the command line:

``python src/xrdpipeline/pyqtgraph_layout.py``

This will open two windows: the UI itself and a smaller window prompting for the input image directory, output analysis results directory, and image control file.

Once these have been selected, the top left of the UI will show the first image in the set of images it finds, overlaid with a series of masks.
You may toggle the visibility of each mask, the visibility of a 2theta circular ring, and the opacity of each mask in the options below it.
You may also toggle the Live Update option, which will automatically update the image to the most recently processed image.
Tapping left and right on the arrow keys will cycle through all images in a particular dataset. Tapping up and down will cycle between datasets.

The top right will show the integrated data for the current image.
The Base Integral has only the experimental and detector masks applied. All integral lines include these masks.
The outlier masked integral uses the full outlier mask, and the texture and spot masked integral only mask out the texture and spot- tagged masks, respectively.
The Texture Phases and Spot Phases show the difference between the base integral with their respective masked integrals; as such, these show the contributions to intensity from the Texture and Spot tagged outliers, respectively.

The lower left shows a contour plot of all integrated lines in the current dataset. This may also be toggled to update itself as more images are processed.
The view may be swapped between any of the available integral lines and defaults to the Outlier Masked integral.

The lower right has multiple tabbed sections, including a copy of the contour plot (to better align with the above integral lines), various statistics on the spot-tagged clusters, the cosine similarity between images, and the User Data section.
The User Data section allows loading in simulated profiles, such as those output by CrystalMaker, to be shown in other graphs. The two current display options are the integral window and spot statistics window.

Note, do not change name or location of the files and folders in the output directory, as this may cause the Results Viewer to not be able to display the results.

Instructions: Mask creation widget
----------------------------------

To launch the widget used to make experimental masks, run:

``python src/xrdpipeline/mask_widget.py``

The program will prompt you for a test image then launch its UI.

A series of buttons allow you to load an image control file and to load or save a mask file in the GSASII .immask format.
Loading an image control file will take a moment; when the maximum 2theta range is filled in with a nonzero value, the file has loaded.
Below that are selectors for an intensity range for the mask and, if you have loaded an image control file, selectors for the 2theta range.

To create a new mask object, select the object from the dropdown menu and hit the "New [Object]" button.
Some objects require an image control file to be loaded to use.

The Polygon, Frame, and Arc objects come with a set of draggable handles to modify the object. You may also modify the text of the object table to adjust the exact values.

For Frames and Polygons, click the New Frame/New Polygon button and then start clicking on the image where you want each new polygon vertex.
When you have enough vertices mapped out, click the Complete Frame/Complete Polygon button.
Polygons will mask the interior of the drawn polygon, and a Frame will mask the exterior section. You may only have one Frame, and will not be allowed to create a second.

For Points, click the New Point button and then select a location on the image. Clicking a new location on the image will update this point's location until you click Complete Point and New Point again.
You may also update the exact pixel location in the text section of the object table.
If you save this mask as an immask file, Points will appear as Spots with radius 1.

For Arcs, select New Arc and click a location near the center of where you wish the arc to be. Five draggable handles will appear.
The center handle can be dragged to move the entire arc segment.
Two handles exist for each of the 2theta and azimuthal range.
If you select Preview Mask and do not see an arc appear in one of the draggable arc objects, ensure you have not swapped the inner and outer handles, then select Clear Preview and Preview Mask again.

For Spots, select New Spot and click a location on the image where you want the spot to be. Two draggable handles will appear at the selected location, one in the center of the spot for moving it and one at the edge to adjust the radius.

For Rings, select New Ring and click two locations on the image where you want the ring's inner and outer edge to be. 

The Preview Mask checkbox lets you preview the current mask. Save Mask will save a .tif file which can be used in the data pipeline.

Tutorials
---------

For more information on usage, please see the tutorials_.

.. _tutorials: https://github.com/AdvancedPhotonSource/XRDdatapipeline/blob/main/docs/tutorials.rst

Credits
-------

This package was created with Cookiecutter_ and the `audreyr/cookiecutter-pypackage`_ project template.

.. _Cookiecutter: https://github.com/audreyr/cookiecutter
.. _`audreyr/cookiecutter-pypackage`: https://github.com/audreyr/cookiecutter-pypackage
