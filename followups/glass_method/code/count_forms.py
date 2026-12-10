import re
V="cause make force compel get induce render trigger spark provoke prompt produce generate create yield ensure guarantee secure require necessitate demand enable allow permit let help assist facilitate foster promote encourage convince inspire motivate persuade oblige stimulate tempt intend prevent stop block hinder inhibit discourage save protect restrain deter blame credit affect influence explain".split()
IRREG={"get":["gets","got","gotten","getting"],"make":["makes","made","making"],"let":["lets","letting"],"stop":["stops","stopped","stopping"],"permit":["permits","permitted","permitting"],"compel":["compels","compelled","compelling"],"spark":["sparks","sparked","sparking"],"credit":["credits","credited","crediting"],"deter":["deters","deterred","deterring"],"block":["blocks","blocked","blocking"]}
def forms(l):
    if l in IRREG: return [l]+IRREG[l]
    if l.endswith("e"): return [l,l+"s",l+"d",l[:-1]+"ing"]
    if l.endswith("y"): return [l,l[:-1]+"ies",l[:-1]+"ied",l+"ing"]
    return [l,l+"s",l+"ed",l+"ing"]
F={f:v for v in V for f in forms(v)}
RX=re.compile(r"\b("+"|".join(sorted(F,key=len,reverse=True))+r")\b",re.I)
