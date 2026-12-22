"""Reviewed source transitions from the original Stage8 v2 pilot implementation."""

SOURCE_PAIRS = {'computational_efficiency/runner.py': ('a3f5bf066453936e8fdd2e03d6bdd87897c19143fa9e6a219e17dfb70159fe19', '51b7c609394a93b6365e58784256380e6b9bd44f02865f803a81ac606be2a41b'), 'computational_efficiency/storage.py': ('f081b9d1a0c48e65e7f825aaba26a95da168af57a188ee8943b4865e4b21e113', '0fe406fdb556b0e2038688a6dc56d06ddb67d370f5b97f508d0228edb38a22db'), 'computational_efficiency/cli.py': ('83bc3d2e2f10ac6ef5836138fc6d1723a22234731a5bd2145b0ffe70d074dd09', '8fecbc1272fe472e02a63c40af3587524c548cca2a312af51fd0b61fe59f9139')}

def compatible_source(path, expected, actual):
    return expected == actual or SOURCE_PAIRS.get(path) == (expected, actual)
