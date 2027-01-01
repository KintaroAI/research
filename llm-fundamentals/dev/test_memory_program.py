import unittest
from continuous import Journal
from memory_program_text import templates,policy,literal
from memory_execute import execute
from handover_stream import observe


class Programs(unittest.TestCase):
    def test_program(self):
        j=Journal()
        observe(j,"d","Alice gave the blue box to Ian.",step=1)
        observe(j,"d","Jane took the blue box from Ian.",step=2)
        observe(j,"d","The blue box has contained the coin throughout.")
        observe(j,"d","Ian is in Paris.")
        observe(j,"d","Ian is in Boston.")
        a=execute(j,"d","coin",4,"middle-city")
        self.assertEqual(a["answer"],"Paris")
        self.assertEqual(a["proof"],[3,1,2,4])
        self.assertEqual(execute(j,"d","coin",5,"middle-city")["answer"],"Boston")
        self.assertEqual(execute(j,"d","coin",5,"middle-city",hide_second=True)["status"],"missing-transfer")
        self.assertIsNone(execute(j,"d","coin",5,None)["answer"])

    def test_local_prompts(self):
        a,b=(set(sum(templates(pilot).values(),[])) for pilot in [True,False])
        self.assertFalse(a&b)
        self.assertEqual(literal("Where is the first owner?"),"initial-city")
        self.assertNotIn("parcel",policy("Who?",0,False,False))
        self.assertIn("parcel",policy("Who?",1,True,False))
