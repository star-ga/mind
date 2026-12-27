# Planted hosts

https://star.ga.みんな/p ends in a label of its own.
https://star.ga.コム/p is the same.
https://star.ga&#46;outside-host.dev/p spells a dot as an entity.
A link [text](https://star.ga\.outside-host.dev/p) with an escaped dot.
https://star.ga;x.outside-host.dev/p keeps a mark inside the host.
https://star.ga!.outside-host.dev/p keeps a mark inside the host too.
https://star.ga&unknownmark;outside-host.dev/p has a name this gate does not decode.
A link [text](https://star.ga'@outside-host.dev/p) has a quote in the user part.
A link [text](https://star.ga|@outside-host.dev/p) has a bar in the user part.
A link [text](https://star.ga(1)@outside-host.dev/p) has a pair in the user part.
<a href="https://star.ga @outside-host.dev/p">a blank in the user part</a>
A link [text](https://star.ga\@outside-host.dev/p) reads two ways.
An address "https:outside-host.dev/p" with no slash.
An address https&colon;//outside-host.dev/p with an entity for the colon.
An address https://&#111;utside-host.dev/p starts with an entity.
An address https&#x3a;&#x2f;&#x2f;outside-host.dev/p is all entities before the host.
An address https://%6f%75%74%73%69%64%65%2d%68%6f%73%74%2e%64%65%76/p is percent coded.
<a href=//outside-host.dev/p>no quote</a>
[text]( //outside-host.dev/p) has a blank before the target.
[ref]:  //outside-host.dev/p
[ref]://outside-host.dev/p
[text](/\outside-host.dev/p) starts with a slash and a backslash.
<a href="\\outside-host.dev/p">two backslashes</a>
[ref]:
  //outside-host.dev/p
<a href="https://star.ga	.outside-host.dev/p">a tab inside</a>
<a href="https://star.ga
.outside-host.dev/p">the value goes over a line end</a>
A name _www.outside-host.dev/p_ between underscores.
A path https://github.com/star-ga/../other-org/x leaves the organisation.
A path https://github.com/star-ga/%2e%2e/other-org/x does the same.
[x](<https://star.ga @outside-host.dev/p>)
[a]: <https://star.ga @outside-host.dev/p>
(https://star.ga)@outside-host.dev/p after a bare parenthesis.
<meta content="0;//outside-host.dev/p">
<a href="https://
https://github.com/star-ga/&#46;&#46;/other-org/x
