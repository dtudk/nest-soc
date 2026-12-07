"""
Physical constants and reference pressures, in SI units.

R and F are the CODATA values (exact since the 2019 SI redefinition, here rounded),
see the `NIST constants <https://physics.nist.gov/cuu/Constants/>`_.
"""

R = 8.314462618
"""
Molar gas constant [J/(mol K)].

Source: `Gas constant (Wikipedia) <https://en.wikipedia.org/wiki/Gas_constant>`_,
`NIST <https://physics.nist.gov/cgi-bin/cuu/Value?r>`_.
"""

P_0 = 1e5
"""
Standard-state pressure [Pa] (1 bar), the reference of the Nernst potentials.

Source: `Standard state (Wikipedia) <https://en.wikipedia.org/wiki/Standard_state>`_,
`NASA Glenn coefficients <https://ntrs.nasa.gov/citations/20020085330>`_.
"""

F = 96485.33212
"""
Faraday constant [C/mol], the charge of one mole of electrons.

Source: `Faraday constant (Wikipedia) <https://en.wikipedia.org/wiki/Faraday_constant>`_,
`NIST <https://physics.nist.gov/cgi-bin/cuu/Value?f>`_.
"""

P_atm = 101325
"""
Standard atmosphere [Pa].

Source: `Standard atmosphere (Wikipedia)
<https://en.wikipedia.org/wiki/Standard_atmosphere_(unit)>`_.
"""
