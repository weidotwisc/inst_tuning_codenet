<details>
<summary>Click to expand Java source</summary>
    
```java
SQLUtility.exists(dc, "select 1 from maxobjectcfg where objectname = 'SYSINDEXTEST'"), false);
		//****************************************************************************
		// create table
		script = Script.loadScriptText("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n" + 
				"<!DOCTYPE script SYSTEM  \"file:///c:/maximo/DBCHANGE/script.dtd\">\r\n" + 
				"<script author=\"Boris Dozortsev\" scriptname=\"createtable\">\r\n" + 
				"	<description>Define database changes for DBChange functionality</description>\r\n" + 
				"	<statements>\r\n" + 
				"		<create_table object=\"SYSINDEXTEST\" type=\"M\">\r\n" + 
				"			<columns>\r\n" + 
				"				<column name=\"ID\" type=\"CHAR\" length=\"12\" notnull=\"true\" />\r\n" + 
				"				<column name=\"NAME\" type=\"VARCHAR\" length=\"50\" notnull=\"true\" />\r\n" + 
				"				<column name=\"DESCRIPTION\" type=\"VARCHAR\" length=\"255\" />\r\n" + 
				"				<column name=\"CREATIONDATE\" type=\"TIMESTAMP\" />\r\n" + 
				"				<column name=\"LASTMODDATE\" type=\"TIMESTAMP\" />\r\n" + 
				"				<column name=\"LASTMODIBY\" type=\"CHAR\" length=\"10\" />\r\n" + 
				"				<column name=\"SITEID\" type=\"CHAR\" length=\"3\" />\r\n" + 
				"				<column name=\"ORGID\" type=\"CHAR\" length=\"3\" />\r\n" + 
				"				<column name=\"SITEORGID\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID2\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID3\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID4\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID5\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID6\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID7\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID8\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID9\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID10\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID11\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID12\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID13\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID14\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID15\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID16\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID17\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID18\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID19\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"				<column name=\"SITEORGID20\" type=\"CHAR\" length=\"6\" />\r\n" + 
				"			</columns>\r\n" + 
				"			<indexes>\r\n" + 
				"				<index name=\"SYSINDEXTEST_PK\" columns=\"ID\" unique=\"true\" />\r\n" + 
				"				<index name=\"SYSINDEXTEST_NAME\" columns=\"NAME\" />\r\n" + 
				"				<index name=\"SYSINDEXTEST_SITEORGID\" columns=\"SITEORGID\" />\r\n" + 
				"			</indexes>\r\n" + 
				"		</create_table>\r\n" + 
				"	</statements>\r\n" + 
				"</script>") ;
		runScript(dc, script) ;
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from maxobject where objectname = 'SYSINDEXTEST'"), true);
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from maxobjectcfg where objectname = 'SYSINDEXTEST'"), true);
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from maxobjectcfg where objectname = 'SYSINDEXTEST'"), true);
		//****************************************************************************
		// create index
		script = Script.loadScriptText("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n" + 
				"<!DOCTYPE script SYSTEM  \"file:///c:/maximo/DBCHANGE/script.dtd\">\r\n" + 
				"<script author=\"Boris Dozortsev\" scriptname=\"createindex\">\r\n" + 
				"	<description>Define database changes for DBChange functionality</description>\r\n" + 
				"	<statements>\r\n" + 
				"		<create_index object=\"SYSINDEXTEST\" indexname=\"SYSINDEXTEST_SITEORGID2\" columns=\"SITEORGID2\" />\r\n" + 
				"	</statements>\r\n" + 
				"</script>") ;
		runScript(dc, script) ;
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from sysindexes where object_id = object_id('SYSINDEXTEST') and name = 'SYSINDEXTEST_SITEORGID2'"), true);
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from sysindexes where object_id = object_id('SYSINDEXTEST') and name = 'SYSINDEXTEST_SITEORGID2'"), true);
		//****************************************************************************
		// drop index
		script = Script.loadScriptText("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n" + 
				"<!DOCTYPE script SYSTEM  \"file:///c:/maximo/DBCHANGE/script.dtd\">\r\n" + 
				"<script author=\"Boris Dozortsev\" scriptname=\"dropindex\">\r\n" + 
				"	<description>Define database changes for DBChange functionality</description>\r\n" + 
				"	<statements>\r\n" + 
				"		<drop_index object=\"SYSINDEXTEST\" indexname=\"SYSINDEXTEST_SITEORGID2\" />\r\n" + 
				"	</statements>\r\n" + 
				"</script>") ;
		runScript(dc, script) ;
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from sysindexes where object_id = object_id('SYSINDEXTEST') and name = 'SYSINDEXTEST_SITEORGID2'"), false);
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from sysindexes where object_id = object_id('SYSINDEXTEST') and name = 'SYSINDEXTEST_SITEORGID2'"), false);
		//****************************************************************************
		// drop table
		script = Script.loadScriptText("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\r\n" + 
				"<!DOCTYPE script SYSTEM  \"file:///c:/maximo/DBCHANGE/script.dtd\">\r\n" + 
				"<script author=\"Boris Dozortsev\" scriptname=\"droptable\">\r\n" + 
				"	<description>Define database changes for DBChange functionality</description>\r\n" + 
				"	<statements>\r\n" + 
				"		<drop_table object=\"SYSINDEXTEST\"></drop_table>\r\n" + 
				"	</statements>\r\n" + 
				"</script>") ;
		runScript(dc, script) ;
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from maxobject where objectname = 'SYSINDEXTEST'"), false);
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from maxobjectcfg where objectname = 'SYSINDEXTEST'"), false);
		Assert.assertEquals(SQLUtility.exists(dc, "select 1 from maxobjectcfg where objectname = 'SYSINDEXTEST'"), false);
	}
}
<filename>maximo/maximo/dbmanage/unittest/TestSystemUpCreateView.java
//
//
// IBM Confidential
// OCO Source Materials
//
// 5724-U18
//
// (C) COPYRIGHT IBM CORP. 2006,2023
//
// The source code for this program is not published or otherwise
// divested of its trade secrets, irrespective of what has been
// deposited with the U.S. Copyright Office.
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
//
</details>```
