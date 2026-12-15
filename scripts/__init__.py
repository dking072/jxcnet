"""Repository command-line tools and their shared validation helpers.

Keeping ``scripts`` as an explicit package prevents unrelated third-party
packages named ``scripts`` from shadowing these modules when a command-line
tool imports another repository script on an HPC installation.
"""
