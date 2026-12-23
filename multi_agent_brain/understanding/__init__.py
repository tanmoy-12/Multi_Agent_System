"""Understanding a request before it is planned.

Two steps run ahead of the planner:

* :mod:`.file_reader` reads every uploaded file -- documents, PDFs, Word,
  PowerPoint, spreadsheets, code, and images through the vision model -- into
  a digest of what it holds;
* :mod:`.request` restates the request as one clear instruction, with the
  files' contents in view, and summarises each file.

The planner plans the restated request; every agent in the run is given the
files' contents.
"""

from .file_reader import CodeBlock, FileDigest, combined_program, read_file, read_files
from .request import Brief, RequestUnderstanding, check_rewrite, mask_file_names

__all__ = ["Brief", "CodeBlock", "FileDigest", "RequestUnderstanding",
           "check_rewrite", "combined_program", "mask_file_names", "read_file",
           "read_files"]
