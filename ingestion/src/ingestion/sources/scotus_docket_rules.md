# SCOTUS docket classification rules
<!-- version: 1 -->
<!-- One ## section per rule, in match order — first match wins. -->
<!-- - match: startswith | contains -->
<!-- - text: one pattern, or alternatives separated by " | " (any one hits). -->
<!-- - case: sensitive | insensitive. Sensitive is load-bearing for -->
<!--   GRANTED/DENIED: a motion-extension grant uses lowercase "granted". -->
<!-- - event: the event when the rule matches. -->
<!-- - before_grant (optional): the event when the row's date is before -->
<!--   the cert-granted date; the plain event applies on/after it (or -->
<!--   when the grant date is unknown). -->
<!-- - requires (optional): a second substring that must also be present, -->
<!--   checked case-sensitively against the raw title. -->
<!-- Order is the other half of the rules: specific before generic -->
<!-- (the opposition rule before the respondent briefs, the amicus rule -->
<!-- after motion/application so a motion for leave stays a motion, -->
<!-- the generic brief_filed last so it only catches named-party briefs). -->
version: 1

## cert_granted_petition
- match: contains
- text: Petition GRANTED
- case: sensitive
- event: cert_granted

## cert_granted_certiorari
- match: contains
- text: certiorari
- case: insensitive
- event: cert_granted
- requires: GRANTED

## cert_denied_petition
- match: contains
- text: Petition DENIED
- case: sensitive
- event: cert_denied

## cert_denied_certiorari
- match: contains
- text: certiorari
- case: insensitive
- event: cert_denied
- requires: DENIED

## petition_filed
- match: startswith
- text: Petition for a writ of certiorari filed
- case: sensitive
- event: petition_filed

## response_opposition
- match: contains
- text: Brief in opposition | in opposition filed
- case: sensitive
- event: response_filed

## waiver_filed
- match: startswith
- text: Waiver
- case: sensitive
- event: waiver_filed

## joint_appendix_filed
- match: startswith
- text: Joint appendix
- case: sensitive
- event: joint_appendix_filed

## application_filed
- match: startswith
- text: Application
- case: sensitive
- event: application_filed

## motion_filed
- match: startswith
- text: Motion
- case: sensitive
- event: motion_filed

## amicus_brief
- match: contains
- text: amicus curiae | amici curiae | amicus brief
- case: insensitive
- event: amicus_brief

## merits_brief_petitioner
- match: startswith
- text: Brief of petitioner | Brief for the petitioner
- case: insensitive
- event: merits_brief_petitioner

## merits_brief_respondent
- match: startswith
- text: Brief of respondent | Brief for the respondent
- case: insensitive
- event: merits_brief_respondent
- before_grant: response_filed

## sur_reply_filed
- match: startswith
- text: Sur-reply
- case: insensitive
- event: sur_reply_filed

## merits_brief_reply
- match: startswith
- text: Reply of | Reply brief
- case: insensitive
- event: merits_brief_reply
- before_grant: reply_filed

## brief_filed
- match: startswith
- text: Brief of | Brief for
- case: insensitive
- event: brief_filed

## oral_argument
- match: startswith
- text: Argued.
- case: sensitive
- event: oral_argument

## opinion_issued
- match: contains
- text: delivered the opinion
- case: sensitive
- event: opinion_issued

## judgment_issued
- match: startswith
- text: judgment issued
- case: insensitive
- event: judgment_issued
